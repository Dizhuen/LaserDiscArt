//! Clean-slate Windows SPTI optical drive transport (v10.0).
//!
//! Sends raw MMC/SCSI commands (`INQUIRY`, `READ CAPACITY`, `SET CD SPEED`, `READ(10)` with FUA)
//! directly via `IOCTL_SCSI_PASS_THROUGH_DIRECT` with a page-aligned transfer buffer and
//! high-resolution monotonic timestamps around `DeviceIoControl`.

use std::time::Instant;

/// Abstract optical drive transport so the geometric ladder can run on real Windows SPTI
/// hardware as well as deterministic simulated drives in unit tests.
pub trait OpticalTransport {
    fn drive_label(&self) -> &str;
    fn inquiry(&mut self) -> Result<String, String>;
    fn read_capacity(&mut self) -> Result<usize, String>;
    /// Sets read speed to maximum CAV (0xFFFF). Failure is non-fatal on some drives.
    fn set_max_read_speed(&mut self);
    /// Reads 1 sector at `lba` (optionally with FUA bit set) and returns completion timestamp
    /// in nanoseconds since transport creation.
    fn read_sector_timed(&mut self, lba: u32, fua: bool) -> Result<u64, String>;
}

/// Enumerates optical CD/DVD/BD drives (`DRIVE_CDROM`) on Windows.
#[cfg(windows)]
pub fn detect_optical_drives() -> Vec<String> {
    let mut drives = Vec::new();
    let mask = unsafe { win_spti::GetLogicalDrives() };
    for idx in 0..26u32 {
        if (mask & (1u32 << idx)) != 0 {
            let letter = (b'A' + idx as u8) as char;
            let root: Vec<u16> = format!("{letter}:\\\0").encode_utf16().collect();
            let kind = unsafe { win_spti::GetDriveTypeW(root.as_ptr()) };
            if kind == win_spti::DRIVE_CDROM {
                drives.push(format!("{letter}:"));
            }
        }
    }
    drives
}

#[cfg(not(windows))]
pub fn detect_optical_drives() -> Vec<String> {
    Vec::new()
}

/// Opens a Windows SPTI handle for the given drive letter (e.g. `"D:"` or `"E:\\"`).
#[cfg(windows)]
pub fn open_spti_drive(drive: &str) -> Result<SptiTransport, String> {
    SptiTransport::open(drive)
}

#[cfg(not(windows))]
pub struct SptiTransport {
    label: String,
    _t0: Instant,
}

#[cfg(not(windows))]
pub fn open_spti_drive(drive: &str) -> Result<SptiTransport, String> {
    Err(format!(
        "Прямой доступ к приводу {drive} (Windows SPTI) доступен только на Windows. Используйте авто-калибровку по фото."
    ))
}

#[cfg(not(windows))]
impl OpticalTransport for SptiTransport {
    fn drive_label(&self) -> &str {
        &self.label
    }
    fn inquiry(&mut self) -> Result<String, String> {
        Err("SPTI недоступен на этой ОС".to_string())
    }
    fn read_capacity(&mut self) -> Result<usize, String> {
        Err("SPTI недоступен на этой ОС".to_string())
    }
    fn set_max_read_speed(&mut self) {}
    fn read_sector_timed(&mut self, _lba: u32, _fua: bool) -> Result<u64, String> {
        Err("SPTI недоступен на этой ОС".to_string())
    }
}

#[cfg(windows)]
mod win_spti {
    use std::ffi::c_void;

    pub const GENERIC_READ: u32 = 0x8000_0000;
    pub const GENERIC_WRITE: u32 = 0x4000_0000;
    pub const FILE_SHARE_READ: u32 = 0x0000_0001;
    pub const FILE_SHARE_WRITE: u32 = 0x0000_0002;
    pub const OPEN_EXISTING: u32 = 3;
    pub const DRIVE_CDROM: u32 = 5;
    pub const IOCTL_SCSI_PASS_THROUGH_DIRECT: u32 = 0x0004_D014;
    pub const SCSI_IOCTL_DATA_IN: u8 = 1;
    pub const SCSI_IOCTL_DATA_UNSPECIFIED: u8 = 2;
    pub const MEM_COMMIT_RESERVE: u32 = 0x3000;
    pub const MEM_RELEASE: u32 = 0x8000;
    pub const PAGE_READWRITE: u32 = 0x04;
    pub const HIGH_PRIORITY_CLASS: u32 = 0x0000_0080;
    pub const THREAD_PRIORITY_HIGHEST: i32 = 2;
    pub const INVALID_HANDLE_VALUE: isize = -1;
    pub const SENSE_LEN: usize = 32;
    pub const BUFFER_BYTES: usize = 65_536;

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct ScsiPassThroughDirect {
        pub length: u16,
        pub scsi_status: u8,
        pub path_id: u8,
        pub target_id: u8,
        pub lun: u8,
        pub cdb_length: u8,
        pub sense_info_length: u8,
        pub data_in: u8,
        pub data_transfer_length: u32,
        pub time_out_value: u32,
        pub data_buffer: *mut c_void,
        pub sense_info_offset: u32,
        pub cdb: [u8; 16],
    }

    #[repr(C)]
    pub struct SptdWithSense {
        pub sptd: ScsiPassThroughDirect,
        pub filler: u32,
        pub sense: [u8; SENSE_LEN],
    }

    #[link(name = "kernel32")]
    extern "system" {
        pub fn CreateFileW(
            lpFileName: *const u16,
            dwDesiredAccess: u32,
            dwShareMode: u32,
            lpSecurityAttributes: *mut c_void,
            dwCreationDisposition: u32,
            dwFlagsAndAttributes: u32,
            hTemplateFile: isize,
        ) -> isize;
        pub fn DeviceIoControl(
            hDevice: isize,
            dwIoControlCode: u32,
            lpInBuffer: *mut c_void,
            nInBufferSize: u32,
            lpOutBuffer: *mut c_void,
            nOutBufferSize: u32,
            lpBytesReturned: *mut u32,
            lpOverlapped: *mut c_void,
        ) -> i32;
        pub fn CloseHandle(hObject: isize) -> i32;
        pub fn GetLastError() -> u32;
        pub fn GetLogicalDrives() -> u32;
        pub fn GetDriveTypeW(lpRootPathName: *const u16) -> u32;
        pub fn VirtualAlloc(
            lpAddress: *mut c_void,
            dwSize: usize,
            flAllocationType: u32,
            flProtect: u32,
        ) -> *mut c_void;
        pub fn VirtualFree(lpAddress: *mut c_void, dwSize: usize, dwFreeType: u32) -> i32;
        pub fn GetCurrentProcess() -> isize;
        pub fn GetCurrentThread() -> isize;
        pub fn SetPriorityClass(hProcess: isize, dwPriorityClass: u32) -> i32;
        pub fn SetThreadPriority(hThread: isize, nPriority: i32) -> i32;
    }
}

#[cfg(windows)]
pub struct SptiTransport {
    label: String,
    handle: isize,
    buf: *mut std::ffi::c_void,
    t0: Instant,
}

#[cfg(windows)]
impl SptiTransport {
    pub fn open(drive: &str) -> Result<Self, String> {
        let clean = drive
            .trim()
            .trim_end_matches('\\')
            .trim_end_matches('/')
            .trim_end_matches(':')
            .to_ascii_uppercase();
        if clean.len() != 1 || !clean.as_bytes()[0].is_ascii_alphabetic() {
            return Err(format!("Некорректная буква привода: {drive}"));
        }
        let dev_path: Vec<u16> = format!("\\\\.\\{clean}:\0").encode_utf16().collect();
        let handle = unsafe {
            win_spti::CreateFileW(
                dev_path.as_ptr(),
                win_spti::GENERIC_READ | win_spti::GENERIC_WRITE,
                win_spti::FILE_SHARE_READ | win_spti::FILE_SHARE_WRITE,
                std::ptr::null_mut(),
                win_spti::OPEN_EXISTING,
                0,
                0,
            )
        };
        if handle == win_spti::INVALID_HANDLE_VALUE || handle == 0 {
            let err = unsafe { win_spti::GetLastError() };
            let hint = if err == 5 {
                " (запустите LaserDiscArt от имени администратора)"
            } else {
                ""
            };
            return Err(format!(
                "Не удалось открыть привод {clean}: (код Windows {err}){hint}"
            ));
        }

        let buf = unsafe {
            win_spti::VirtualAlloc(
                std::ptr::null_mut(),
                win_spti::BUFFER_BYTES,
                win_spti::MEM_COMMIT_RESERVE,
                win_spti::PAGE_READWRITE,
            )
        };
        if buf.is_null() {
            unsafe {
                win_spti::CloseHandle(handle);
            }
            return Err("Ошибка VirtualAlloc для буфера SPTI".to_string());
        }

        unsafe {
            let _ = win_spti::SetPriorityClass(
                win_spti::GetCurrentProcess(),
                win_spti::HIGH_PRIORITY_CLASS,
            );
            let _ = win_spti::SetThreadPriority(
                win_spti::GetCurrentThread(),
                win_spti::THREAD_PRIORITY_HIGHEST,
            );
        }

        Ok(Self {
            label: format!("{clean}:"),
            handle,
            buf,
            t0: Instant::now(),
        })
    }

    fn execute(&mut self, cdb: &[u8], data_len: usize, timeout_s: u32) -> Result<(u64, Vec<u8>), String> {
        if cdb.len() > 16 {
            return Err("CDB превышает 16 байт".to_string());
        }
        if data_len > win_spti::BUFFER_BYTES {
            return Err("Запрос превышает размер буфера SPTI".to_string());
        }

        let mut req = win_spti::SptdWithSense {
            sptd: win_spti::ScsiPassThroughDirect {
                length: std::mem::size_of::<win_spti::ScsiPassThroughDirect>() as u16,
                scsi_status: 0,
                path_id: 0,
                target_id: 0,
                lun: 0,
                cdb_length: cdb.len() as u8,
                sense_info_length: win_spti::SENSE_LEN as u8,
                data_in: if data_len > 0 {
                    win_spti::SCSI_IOCTL_DATA_IN
                } else {
                    win_spti::SCSI_IOCTL_DATA_UNSPECIFIED
                },
                data_transfer_length: data_len as u32,
                time_out_value: timeout_s,
                data_buffer: if data_len > 0 {
                    self.buf
                } else {
                    std::ptr::null_mut()
                },
                sense_info_offset: (std::mem::size_of::<win_spti::ScsiPassThroughDirect>()
                    + std::mem::size_of::<u32>()) as u32,
                cdb: [0u8; 16],
            },
            filler: 0,
            sense: [0u8; win_spti::SENSE_LEN],
        };
        for (i, &b) in cdb.iter().enumerate() {
            req.sptd.cdb[i] = b;
        }

        let req_size = std::mem::size_of::<win_spti::SptdWithSense>() as u32;
        let mut returned: u32 = 0;

        let ok = unsafe {
            win_spti::DeviceIoControl(
                self.handle,
                win_spti::IOCTL_SCSI_PASS_THROUGH_DIRECT,
                (&mut req as *mut win_spti::SptdWithSense) as *mut std::ffi::c_void,
                req_size,
                (&mut req as *mut win_spti::SptdWithSense) as *mut std::ffi::c_void,
                req_size,
                &mut returned,
                std::ptr::null_mut(),
            )
        };
        let t_done_ns = self.t0.elapsed().as_nanos() as u64;

        if ok == 0 {
            let err = unsafe { win_spti::GetLastError() };
            return Err(format!("Ошибка DeviceIoControl (код {err})"));
        }
        if req.sptd.scsi_status != 0 {
            let sk = req.sense[2] & 0x0F;
            let asc = req.sense[12];
            let ascq = req.sense[13];
            return Err(format!(
                "SCSI ошибка (status=0x{:02X}, SK=0x{:X}, ASC=0x{:02X}, ASCQ=0x{:02X})",
                req.sptd.scsi_status, sk, asc, ascq
            ));
        }

        let mut out = Vec::new();
        if data_len > 0 {
            let got = (req.sptd.data_transfer_length as usize).min(data_len);
            out.resize(got, 0);
            unsafe {
                std::ptr::copy_nonoverlapping(self.buf as *const u8, out.as_mut_ptr(), got);
            }
        }
        Ok((t_done_ns, out))
    }
}

#[cfg(windows)]
impl Drop for SptiTransport {
    fn drop(&mut self) {
        unsafe {
            if !self.buf.is_null() {
                win_spti::VirtualFree(self.buf, 0, win_spti::MEM_RELEASE);
                self.buf = std::ptr::null_mut();
            }
            if self.handle != 0 && self.handle != win_spti::INVALID_HANDLE_VALUE {
                win_spti::CloseHandle(self.handle);
                self.handle = 0;
            }
        }
    }
}

#[cfg(windows)]
impl OpticalTransport for SptiTransport {
    fn drive_label(&self) -> &str {
        &self.label
    }

    fn inquiry(&mut self) -> Result<String, String> {
        let cdb = [0x12u8, 0, 0, 0, 36, 0];
        let (_, data) = self.execute(&cdb, 36, 10)?;
        if data.len() < 32 {
            return Ok(format!("Optical Drive {}", self.label));
        }
        let vendor = String::from_utf8_lossy(&data[8..16]).trim().to_string();
        let product = String::from_utf8_lossy(&data[16..32]).trim().to_string();
        Ok(format!("{vendor} {product}").trim().to_string())
    }

    fn read_capacity(&mut self) -> Result<usize, String> {
        let cdb = [0x25u8, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let (_, data) = self.execute(&cdb, 8, 15)?;
        if data.len() < 8 {
            return Err("READ CAPACITY вернул неполный ответ".to_string());
        }
        let last_lba = u32::from_be_bytes([data[0], data[1], data[2], data[3]]) as usize;
        Ok(last_lba + 1)
    }

    fn set_max_read_speed(&mut self) {
        let cdb = [0xBBu8, 0, 0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0, 0, 0];
        let _ = self.execute(&cdb, 0, 10);
    }

    fn read_sector_timed(&mut self, lba: u32, fua: bool) -> Result<u64, String> {
        let flags = if fua { 0x08u8 } else { 0x00u8 };
        let b = lba.to_be_bytes();
        let cdb = [0x28u8, flags, b[0], b[1], b[2], b[3], 0, 0, 1, 0];
        let (t_ns, _) = self.execute(&cdb, 2048, 20)?;
        Ok(t_ns)
    }
}
