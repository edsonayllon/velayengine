//! The menu bar. On macOS that's where people look for a new window (File ▸ New Window), so
//! Velay's windows put their commands there. Each game runs in its own process with its own
//! menu bar, so each one installs its own. Other platforms have no menu bar here and keep the
//! keyboard shortcuts ([`crate::window::is_hub_shortcut`]).

/// A command chosen from the menu bar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MenuCommand {
    /// File ▸ New Window, in a game or the studio: back to the hub to open another project.
    NewWindow,
    /// File ▸ New World, in the hub.
    NewWorld,
    /// File ▸ Add Folder…, in the hub.
    AddFolder,
}

/// The installed menu bar. Keep it alive for as long as the window: its items live here.
pub(crate) struct AppMenu {
    #[cfg(target_os = "macos")]
    mac: mac::Menu,
}

impl AppMenu {
    /// The menu for a game, viewer or studio window: File ▸ New Window and Close Window. Only
    /// when the hub opened it (`None` otherwise, leaving the system's default menu), so a
    /// game run from a terminal, or an exported game, never offers a hub it doesn't have.
    pub fn for_game() -> Option<AppMenu> {
        std::env::var_os(crate::window::HUB_SHOW)?;
        Self::install(&[MenuCommand::NewWindow])
    }

    /// The hub's menu: File ▸ New World and (where there's a folder picker) Add Folder….
    pub fn for_hub(can_add_folder: bool) -> Option<AppMenu> {
        let items: &[MenuCommand] =
            if can_add_folder { &[MenuCommand::NewWorld, MenuCommand::AddFolder] } else { &[MenuCommand::NewWorld] };
        Self::install(items)
    }

    #[cfg(target_os = "macos")]
    fn install(file: &[MenuCommand]) -> Option<AppMenu> {
        match mac::Menu::install(file) {
            Ok(mac) => Some(AppMenu { mac }),
            Err(e) => {
                log::warn!("could not set up the menu bar: {e}");
                None
            }
        }
    }

    #[cfg(not(target_os = "macos"))]
    fn install(_file: &[MenuCommand]) -> Option<AppMenu> {
        None
    }

    /// The next command chosen from the menu, if any. Call once per turn of the event loop.
    pub fn poll(&self) -> Option<MenuCommand> {
        #[cfg(target_os = "macos")]
        return self.mac.poll();
        #[cfg(not(target_os = "macos"))]
        None
    }
}

#[cfg(target_os = "macos")]
mod mac {
    use super::MenuCommand;
    use muda::accelerator::{Accelerator, Code, Modifiers};
    use muda::{MenuEvent, MenuId, MenuItem, PredefinedMenuItem, Submenu};

    pub struct Menu {
        _bar: muda::Menu,
        items: Vec<(MenuId, MenuCommand)>,
    }

    impl Menu {
        /// Replaces the app's menu bar: the app menu, File (with `file`'s commands, then Close
        /// Window) and Window. Must run on the main thread once the app is up (from `resumed`).
        pub fn install(file: &[MenuCommand]) -> muda::Result<Menu> {
            let cmd = Modifiers::META; // ⌘
            let bar = muda::Menu::new();
            let app = Submenu::new("Velay", true);
            app.append_items(&[
                &PredefinedMenuItem::about(None, None),
                &PredefinedMenuItem::separator(),
                &PredefinedMenuItem::services(None),
                &PredefinedMenuItem::separator(),
                &PredefinedMenuItem::hide(None),
                &PredefinedMenuItem::hide_others(None),
                &PredefinedMenuItem::show_all(None),
                &PredefinedMenuItem::separator(),
                &PredefinedMenuItem::quit(None),
            ])?;
            let menu_file = Submenu::new("File", true);
            let mut items = Vec::new();
            for &c in file {
                let (text, key) = match c {
                    MenuCommand::NewWindow => ("New Window", Accelerator::new(cmd | Modifiers::SHIFT, Code::KeyN)),
                    MenuCommand::NewWorld => ("New World", Accelerator::new(cmd, Code::KeyN)),
                    MenuCommand::AddFolder => ("Add Folder…", Accelerator::new(cmd, Code::KeyO)),
                };
                let item = MenuItem::new(text, true, Some(key));
                items.push((item.id().clone(), c));
                menu_file.append(&item)?;
            }
            menu_file.append_items(&[&PredefinedMenuItem::separator(), &PredefinedMenuItem::close_window(None)])?;
            let window = Submenu::new("Window", true);
            window.append_items(&[
                &PredefinedMenuItem::minimize(None),
                &PredefinedMenuItem::zoom(None),
                &PredefinedMenuItem::fullscreen(None),
                &PredefinedMenuItem::separator(),
                &PredefinedMenuItem::bring_all_to_front(None),
            ])?;
            bar.append_items(&[&app, &menu_file, &window])?;
            bar.init_for_nsapp();
            window.set_as_windows_menu_for_nsapp();
            Ok(Menu { _bar: bar, items })
        }

        pub fn poll(&self) -> Option<MenuCommand> {
            while let Ok(e) = MenuEvent::receiver().try_recv() {
                if let Some((_, c)) = self.items.iter().find(|(id, _)| *id == e.id) {
                    return Some(*c);
                }
            }
            None
        }
    }
}
