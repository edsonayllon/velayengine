//! The on-screen keyboard of an Android phone (`dev.velay.VelayPhone`), kept with the game's own
//! text fields ([`super::typing`]), and what of the screen its camera covers.

use super::typing::{self, Follow, Mirror};
use jni_sys::{JNIEnv, JNINativeMethod, jclass, jlong, jobject, jstring, jvalue};
use std::ffi::{CString, c_void};
use velay_platform::java::{self, Java};
use web_time::Instant;

const CLASS: &str = "dev.velay.VelayPhone";

/// `VelayPhone.edited(field, step, value)`, called by Java on the main thread.
extern "system" fn edited(env: *mut JNIEnv, _class: jclass, field: jlong, step: jstring, value: jstring) {
    // SAFETY: called by the JVM with this thread's live env and live strings.
    let j = unsafe { Java::from_env(env) };
    if let Some(e) = typing::edit(field as u64, &j.text(step), &j.text(value)) {
        typing::push(e);
    }
}

/// The phone's keyboard, for the running activity.
pub struct Keyboard {
    /// The activity's global reference, or null in a build without the Java half.
    activity: jobject,
    mirror: Mirror,
    looked: Option<Instant>,
}

impl Keyboard {
    /// Takes the keyboard of `activity` (a global reference).
    pub fn start(activity: *mut c_void) -> Keyboard {
        let ready = java::with(|j| {
            let class = j.app_class(CLASS)?;
            let (name, sig) =
                (CString::new("edited").unwrap(), CString::new("(JLjava/lang/String;Ljava/lang/String;)V").unwrap());
            let method = JNINativeMethod {
                name: name.as_ptr() as *mut _,
                signature: sig.as_ptr() as *mut _,
                fnPtr: edited as *mut c_void,
            };
            // SAFETY: a live env and class; `edited` matches the signature it's registered under.
            unsafe { ((**j.env()).RegisterNatives.unwrap())(j.env(), class, &method, 1) };
            j.check("registering the keyboard's callback")
        });
        if let Err(e) = &ready {
            log::warn!("no on-screen keyboard: {e}");
        }
        let activity = if ready.is_ok() { activity as jobject } else { std::ptr::null_mut() };
        Keyboard { activity, mirror: Mirror::default(), looked: None }
    }

    /// What was typed, before the game hears of it.
    pub fn heard(&mut self, edit: &velay_core::TextEdit) {
        self.mirror.heard(edit);
    }

    /// Opens, corrects or closes the keyboard, as the game's fields say once it has heard it all.
    pub fn follow(&mut self, field: Option<typing::Field>) {
        if self.activity.is_null() {
            return;
        }
        let told = match self.mirror.follow(field) {
            None => return,
            Some(Follow::Open(f)) => {
                self.tell("open", &[&f.id.to_string(), &f.value, &f.hint, &f.max.to_string(), f.caps, f.enter])
            }
            Some(Follow::Show(text)) => self.tell("show", &[&text]),
            Some(Follow::Close) => self.tell("close", &[]),
        };
        if let Err(e) = told {
            log::warn!("the keyboard: {e}");
        }
    }

    /// Calls a static method that takes the activity and `args`, all strings.
    fn tell(&self, method: &str, args: &[&str]) -> Result<(), String> {
        java::with(|j| {
            let mut all = vec![jvalue { l: self.activity }];
            for a in args {
                all.push(jvalue { l: j.string(a)? });
            }
            let sig = format!("(Landroid/app/Activity;{})V", "Ljava/lang/String;".repeat(args.len()));
            j.run_static(j.app_class(CLASS)?, method, &sig, &all)
        })
    }

    /// What the camera covers of the screen (`HostState::safe_area`), looked at twice a second:
    /// it goes round with the phone.
    pub fn margins(&mut self) -> Option<[u32; 4]> {
        if self.activity.is_null() || self.looked.is_some_and(|t| t.elapsed().as_millis() < 500) {
            return None;
        }
        self.looked = Some(Instant::now());
        let said = java::with(|j| {
            let s = j.call_static(j.app_class(CLASS)?, "margins", "()Ljava/lang/String;", &[])?;
            Ok(j.text(s))
        });
        let all: Vec<u32> = said.ok()?.split(' ').filter_map(|n| n.parse().ok()).collect();
        all.try_into().ok()
    }
}
