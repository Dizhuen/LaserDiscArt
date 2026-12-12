#[derive(Debug, Clone, Default)]
pub struct PhysicalMediaInfo {
    pub media_id: String,
    pub data_start_psn: u32,
    pub data_end_psn: u32,
    pub channel_bit_length_nm: f64,
    pub nominal_pitch_um: f64,
}

#[cfg(windows)]
pub mod platform {
    use super::PhysicalMediaInfo;
    use std::ffi::c_void;
    use std::time::Instant;

    type Handle = *mut c_void;
    const INVALID_HANDLE_VALUE: Handle = -1isize as Handle;
    const GENERIC_READ: u32 = 0x8000_0000;
    const GENERIC_WRITE: u32 = 0x4000_0000;
    const FILE_SHARE_READ: u32 = 1;
    const FILE_SHARE_WRITE: u32 = 2;
    const OPEN_EXISTING: u32 = 3;
    const DRIVE_CDROM: u32 = 5;
    const IOCTL_SCSI_PASS_THROUGH_DIRECT: u32 = 0x0004_D014;
    const SCSI_IOCTL_DATA_OUT: u8 = 0;
    const SCSI_IOCTL_DATA_IN: u8 = 1;
    const SCSI_IOCTL_DATA_UNSPECIFIED: u8 = 2;
    const THREAD_PRIORITY_NORMAL: i32 = 0;
    const THREAD_PRIORITY_HIGHEST: i32 = 2;
    const THREAD_PRIORITY_TIME_CRITICAL: i32 = 15;

    #[repr(C)]
    struct ScsiPassThroughDirect {
        length: u16,
        scsi_status: u8,
        path_id: u8,
        target_id: u8,
        lun: u8,
        cdb_length: u8,
        sense_info_length: u8,
        data_in: u8,
        data_transfer_length: u32,
        time_out_value: u32,
        data_buffer: *mut u8,
        sense_info_offset: u32,
        cdb: [u8; 16],
    }

    #[repr(C)]
    struct SptdWithSense {
        sptd: ScsiPassThroughDirect,
        sense: [u8; 32],
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetLogicalDrives() -> u32;
        fn GetDriveTypeW(lpRootPathName: *const u16) -> u32;
        fn CreateFileW(
            lpFileName: *const u16,
            dwDesiredAccess: u32,
            dwShareMode: u32,
            lpSecurityAttributes: *mut c_void,
            dwCreationDisposition: u32,
            dwFlagsAndAttributes: u32,
            hTemplateFile: Handle,
        ) -> Handle;
        fn DeviceIoControl(
            hDevice: Handle,
            dwIoControlCode: u32,
            lpInBuffer: *mut c_void,
            nInBufferSize: u32,
            lpOutBuffer: *mut c_void,
            nOutBufferSize: u32,
            lpBytesReturned: *mut u32,
            lpOverlapped: *mut c_void,
        ) -> i32;
        fn CloseHandle(hObject: Handle) -> i32;
        fn GetLastError() -> u32;
        fn GetCurrentThread() -> Handle;
        fn SetThreadPriority(hThread: Handle, nPriority: i32) -> i32;
        fn SetThreadAffinityMask(hThread: Handle, dwThreadAffinityMask: usize) -> usize;
    }

    #[link(name = "winmm")]
    extern "system" {
        fn timeBeginPeriod(uPeriod: u32) -> u32;
        fn timeEndPeriod(uPeriod: u32) -> u32;
    }

    pub struct HighPriorityGuard {
        prev_affinity: usize,
    }

    impl HighPriorityGuard {
        pub fn enter() -> Self {
            let prev_affinity = unsafe {
                let _ = timeBeginPeriod(1);
                let h = GetCurrentThread();
                if SetThreadPriority(h, THREAD_PRIORITY_TIME_CRITICAL) == 0 {
                    let _ = SetThreadPriority(h, THREAD_PRIORITY_HIGHEST);
                }
                SetThreadAffinityMask(h, 1usize)
            };
            Self { prev_affinity }
        }
    }

    impl Drop for HighPriorityGuard {
        fn drop(&mut self) {
            unsafe {
                let h = GetCurrentThread();
                if self.prev_affinity != 0 {
                    let _ = SetThreadAffinityMask(h, self.prev_affinity);
                }
                let _ = SetThreadPriority(h, THREAD_PRIORITY_NORMAL);
                let _ = timeEndPeriod(1);
            }
        }
    }

    pub fn list_optical_drives() -> Vec<String> {
        let mut out = Vec::new();
        let mask = unsafe { GetLogicalDrives() };
        for i in 0..26u8 {
            if (mask & (1 << i)) == 0 { continue; }
            let letter = (b'A' + i) as char;
            let root: Vec<u16> = format!("{letter}:\\\0").encode_utf16().collect();
            if unsafe { GetDriveTypeW(root.as_ptr()) } == DRIVE_CDROM {
                out.push(format!("{letter}:"));
            }
        }
        out
    }

    pub struct OpticalDrive {
        handle: Handle,
        buf: Vec<u8>,
    }

    impl Drop for OpticalDrive {
        fn drop(&mut self) {
            if !self.handle.is_null() && self.handle != INVALID_HANDLE_VALUE {
                unsafe { CloseHandle(self.handle); }
            }
        }
    }

    impl OpticalDrive {
        pub fn open(drive_letter: &str) -> Result<Self, String> {
            let letter = drive_letter
                .chars()
                .find(|c| c.is_ascii_alphabetic())
                .ok_or_else(|| "Некорректная буква привода.".to_string())?
                .to_ascii_uppercase();
            let path: Vec<u16> = format!("\\\\.\\{letter}:\0").encode_utf16().collect();
            let handle = unsafe {
                CreateFileW(
                    path.as_ptr(),
                    GENERIC_READ | GENERIC_WRITE,
                    FILE_SHARE_READ | FILE_SHARE_WRITE,
                    std::ptr::null_mut(),
                    OPEN_EXISTING,
                    0,
                    std::ptr::null_mut(),
                )
            };
            if handle == INVALID_HANDLE_VALUE || handle.is_null() {
                let err = unsafe { GetLastError() };
                return Err(format!(
                    "Не удалось открыть привод {letter}: (Win32 error {err}). Запустите LaserDiscArt от имени администратора и закройте ImgBurn."
                ));
            }
            Ok(Self { handle, buf: vec![0u8; 64 * 1024] })
        }

        fn scsi_cmd(
            &mut self,
            cdb: &[u8],
            data_in: u8,
            transfer_len: usize,
            timeout_s: u32,
        ) -> Result<Instant, String> {
            if self.buf.len() < transfer_len {
                self.buf.resize(transfer_len, 0);
            }
            let mut pkt = SptdWithSense {
                sptd: ScsiPassThroughDirect {
                    length: std::mem::size_of::<ScsiPassThroughDirect>() as u16,
                    scsi_status: 0,
                    path_id: 0,
                    target_id: 0,
                    lun: 0,
                    cdb_length: cdb.len() as u8,
                    sense_info_length: 32,
                    data_in,
                    data_transfer_length: transfer_len as u32,
                    time_out_value: timeout_s,
                    data_buffer: if transfer_len > 0 { self.buf.as_mut_ptr() } else { std::ptr::null_mut() },
                    sense_info_offset: std::mem::size_of::<ScsiPassThroughDirect>() as u32,
                    cdb: [0u8; 16],
                },
                sense: [0u8; 32],
            };
            pkt.sptd.cdb[..cdb.len()].copy_from_slice(cdb);
            let mut returned = 0u32;
            let ok = unsafe {
                DeviceIoControl(
                    self.handle,
                    IOCTL_SCSI_PASS_THROUGH_DIRECT,
                    &mut pkt as *mut _ as *mut c_void,
                    std::mem::size_of::<SptdWithSense>() as u32,
                    &mut pkt as *mut _ as *mut c_void,
                    std::mem::size_of::<SptdWithSense>() as u32,
                    &mut returned,
                    std::ptr::null_mut(),
                )
            };
            let t_done = Instant::now();
            if ok == 0 {
                let err = unsafe { GetLastError() };
                return Err(format!("SCSI IOCTL ошибка (Win32 {err})."));
            }
            if pkt.sptd.scsi_status != 0 {
                let sk = pkt.sense[2] & 0x0F;
                let asc = pkt.sense[12];
                let ascq = pkt.sense[13];
                return Err(format!(
                    "SCSI status 0x{:02X} (SK=0x{:X} ASC=0x{:02X} ASCQ=0x{:02X})",
                    pkt.sptd.scsi_status, sk, asc, ascq
                ));
            }
            Ok(t_done)
        }

        pub fn set_cd_speed(&mut self, read_kbps: u16) {
            let mut cdb = [0u8; 12];
            cdb[0] = 0xBB;
            cdb[2..4].copy_from_slice(&read_kbps.to_be_bytes());
            cdb[4..6].copy_from_slice(&0xFFFFu16.to_be_bytes());
            let _ = self.scsi_cmd(&cdb, SCSI_IOCTL_DATA_UNSPECIFIED, 0, 5);
        }

        pub fn set_streaming_cav(&mut self, read_kbps: u32, end_lba: u32) {
            let mut desc = [0u8; 28];
            if read_kbps == 0 {
                desc[0] = 0x04;
            } else {
                desc[0] = 0x00;
                desc[8..12].copy_from_slice(&end_lba.to_be_bytes());
                desc[12..16].copy_from_slice(&read_kbps.to_be_bytes());
                desc[16..20].copy_from_slice(&1000u32.to_be_bytes());
                desc[20..24].copy_from_slice(&0xFFFFu32.to_be_bytes());
                desc[24..28].copy_from_slice(&1000u32.to_be_bytes());
            }
            self.buf[..28].copy_from_slice(&desc);
            let mut cdb = [0u8; 12];
            cdb[0] = 0xB6;
            cdb[9..11].copy_from_slice(&28u16.to_be_bytes());
            let _ = self.scsi_cmd(&cdb, SCSI_IOCTL_DATA_OUT, 28, 5);
        }

        pub fn read_dvd_physical_info(&mut self) -> Option<PhysicalMediaInfo> {
            let mut info = PhysicalMediaInfo {
                media_id: String::new(),
                data_start_psn: 0x030000,
                data_end_psn: 0,
                channel_bit_length_nm: 133.33,
                nominal_pitch_um: 0.74,
            };
            let mut cdb0 = [0u8; 12];
            cdb0[0] = 0xAD;
            cdb0[7] = 0x00;
            cdb0[8..10].copy_from_slice(&2052u16.to_be_bytes());
            if self.scsi_cmd(&cdb0, SCSI_IOCTL_DATA_IN, 2052, 8).is_ok() {
                let pfi = &self.buf[4..2052];
                let density_byte = pfi[3];
                let lin_code = (density_byte >> 4) & 0x0F;
                let pitch_code = density_byte & 0x0F;
                info.channel_bit_length_nm = match lin_code { 0 => 133.33, 1 => 146.50, _ => 133.33 };
                info.nominal_pitch_um = match pitch_code { 0 => 0.74, 1 => 0.80, _ => 0.74 };
                info.data_start_psn = u32::from_be_bytes([0, pfi[5], pfi[6], pfi[7]]);
                info.data_end_psn = u32::from_be_bytes([0, pfi[9], pfi[10], pfi[11]]);
            }
            let mut cdb11 = [0u8; 12];
            cdb11[0] = 0xAD;
            cdb11[7] = 0x11;
            cdb11[8..10].copy_from_slice(&260u16.to_be_bytes());
            if self.scsi_cmd(&cdb11, SCSI_IOCTL_DATA_IN, 260, 8).is_ok() {
                let adip = &self.buf[4..260];
                if adip.len() >= 31 {
                    let mfg: String = adip[19..27].iter().copied().filter(|&b| b.is_ascii_graphic() || b == b' ').map(|b| b as char).collect();
                    let mtype: String = adip[27..30].iter().copied().filter(|&b| b.is_ascii_graphic() || b == b' ').map(|b| b as char).collect();
                    let combined = format!("{} {}", mfg.trim(), mtype.trim()).trim().to_string();
                    if !combined.is_empty() { info.media_id = combined; }
                }
            }
            Some(info)
        }

        pub fn inquiry_model(&mut self) -> String {
            let cdb = [0x12u8, 0, 0, 0, 36, 0];
            if self.scsi_cmd(&cdb, SCSI_IOCTL_DATA_IN, 36, 5).is_ok() {
                let vendor = String::from_utf8_lossy(&self.buf[8..16]).trim().to_string();
                let prod = String::from_utf8_lossy(&self.buf[16..32]).trim().to_string();
                return format!("{vendor} {prod}").trim().to_string();
            }
            "Optical Drive".to_string()
        }

        pub fn read_capacity(&mut self) -> Result<usize, String> {
            let cdb = [0x25u8, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            self.scsi_cmd(&cdb, SCSI_IOCTL_DATA_IN, 8, 10)?;
            let last_lba = u32::from_be_bytes([self.buf[0], self.buf[1], self.buf[2], self.buf[3]]);
            Ok((last_lba as usize).saturating_add(1))
        }

        pub fn read12_fua(&mut self, lba: usize, blocks: u32) -> Result<Instant, String> {
            let mut cdb = [0u8; 12];
            cdb[0] = 0xA8;
            cdb[1] = 0x08;
            cdb[2..6].copy_from_slice(&(lba as u32).to_be_bytes());
            cdb[6..10].copy_from_slice(&blocks.to_be_bytes());
            self.scsi_cmd(&cdb, SCSI_IOCTL_DATA_IN, (blocks as usize) * 2048, 10)
        }
    }
}

#[cfg(not(windows))]
pub mod platform {
    pub fn list_optical_drives() -> Vec<String> {
        Vec::new()
    }
            }
