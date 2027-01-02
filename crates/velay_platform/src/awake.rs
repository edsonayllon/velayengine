//! Keeps a computer's screen on while a game plays (`export.keep_awake`): a table watched, or
//! played with few presses, mustn't go dark. Phones and web pages have their own ways, in the player.

/// The screen stays on until this is dropped.
pub struct Awake {
    #[cfg(target_os = "macos")]
    id: u32,
    #[cfg(target_os = "linux")]
    holder: Option<std::process::Child>,
}

impl Awake {
    /// Keeps the screen on for the game called `name`. On a system that refuses, or has no way,
    /// the screen does as it always does.
    pub fn hold(name: &str) -> Awake {
        #[cfg(target_os = "macos")]
        {
            Awake { id: mac::hold(name) }
        }
        #[cfg(target_os = "windows")]
        {
            let _ = name;
            win::set(win::CONTINUOUS | win::SYSTEM | win::DISPLAY);
            Awake {}
        }
        #[cfg(target_os = "linux")]
        {
            use std::process::{Command, Stdio};
            // systemd holds it for as long as the command runs, and the command as long as the
            // game does, however the game ends.
            let holder = Command::new("systemd-inhibit")
                .args(["--what=idle", "--mode=block", "--why=Playing"])
                .arg(format!("--who={name}"))
                .args(["tail", "-f", "/dev/null", &format!("--pid={}", std::process::id())])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn();
            Awake { holder: holder.ok() }
        }
        #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
        {
            let _ = name;
            Awake {}
        }
    }
}

impl Drop for Awake {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        mac::release(self.id);
        #[cfg(target_os = "windows")]
        win::set(win::CONTINUOUS);
        #[cfg(target_os = "linux")]
        if let Some(mut c) = self.holder.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

#[cfg(target_os = "windows")]
mod win {
    pub const CONTINUOUS: u32 = 0x8000_0000;
    pub const SYSTEM: u32 = 1;
    pub const DISPLAY: u32 = 2;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetThreadExecutionState(flags: u32) -> u32;
    }

    pub fn set(flags: u32) {
        // SAFETY: takes flags by value; an unknown combination is refused with 0.
        unsafe { SetThreadExecutionState(flags) };
    }
}

#[cfg(target_os = "macos")]
mod mac {
    use std::ffi::{CString, c_char, c_void};

    #[link(name = "IOKit", kind = "framework")]
    unsafe extern "C" {
        fn IOPMAssertionCreateWithName(kind: *const c_void, level: u32, name: *const c_void, id: *mut u32) -> i32;
        fn IOPMAssertionRelease(id: u32) -> i32;
    }
    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFStringCreateWithCString(allocator: *const c_void, text: *const c_char, encoding: u32) -> *const c_void;
        fn CFRelease(object: *const c_void);
    }

    /// `kCFStringEncodingUTF8`.
    const UTF8: u32 = 0x0800_0100;
    /// `kIOPMAssertionLevelOn`.
    const ON: u32 = 255;

    /// The assertion's id, or 0 where the system refused.
    pub fn hold(name: &str) -> u32 {
        let name = CString::new(name).unwrap_or_default();
        let mut id = 0;
        // SAFETY: both strings live through the call and are released after it; null is checked.
        unsafe {
            let kind = CFStringCreateWithCString(std::ptr::null(), c"PreventUserIdleDisplaySleep".as_ptr(), UTF8);
            let name = CFStringCreateWithCString(std::ptr::null(), name.as_ptr(), UTF8);
            if !kind.is_null() && !name.is_null() && IOPMAssertionCreateWithName(kind, ON, name, &mut id) != 0 {
                id = 0;
            }
            for s in [kind, name] {
                if !s.is_null() {
                    CFRelease(s);
                }
            }
        }
        id
    }

    pub fn release(id: u32) {
        if id != 0 {
            // SAFETY: an id this module was given and hasn't released.
            unsafe { IOPMAssertionRelease(id) };
        }
    }
}
