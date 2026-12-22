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
    /// File ▸ Import…, in the hub.
    AddFolder,
    /// File ▸ Rename…, in the hub: the chosen world.
    Rename,
    /// File ▸ Remove from Hub, in the hub: the chosen world leaves the list (its files stay).
    Remove,
    /// Edit ▸ Undo, in the hub: brings back the last world removed.
    Undo,
}

/// What the person chose from a world's menu in the hub (a right-click on its picture).
/// Only macOS has that menu, so nothing makes one elsewhere.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) enum WorldChoice {
    Open,
    Rename,
    ShowInFinder,
    Remove,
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

    /// The hub's menu: File ▸ New World, Import… (where there's a folder picker), Rename…
    /// and Remove from Hub; Edit ▸ Undo.
    pub fn for_hub(can_add_folder: bool) -> Option<AppMenu> {
        let mut items = vec![MenuCommand::NewWorld];
        if can_add_folder {
            items.push(MenuCommand::AddFolder);
        }
        items.extend([MenuCommand::Rename, MenuCommand::Remove, MenuCommand::Undo]);
        Self::install(&items)
    }

    /// Shows a world's menu at the pointer in `window` and waits for the choice (`None` if the
    /// person dismissed it). macOS only; elsewhere the keyboard does the same (F2 renames,
    /// Delete removes).
    pub fn world_menu(&self, window: &winit::window::Window) -> Option<WorldChoice> {
        #[cfg(target_os = "macos")]
        return mac::world_menu(window);
        #[cfg(not(target_os = "macos"))]
        {
            let _ = window;
            None
        }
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
    use super::{MenuCommand, WorldChoice};
    use muda::accelerator::{Accelerator, Code, Modifiers};
    use muda::{ContextMenu, MenuEvent, MenuId, MenuItem, PredefinedMenuItem, Submenu};
    use winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};

    /// A world's menu at the pointer: Open, Rename…, Show in Finder, then Remove from Hub.
    pub fn world_menu(window: &winit::window::Window) -> Option<WorldChoice> {
        let RawWindowHandle::AppKit(handle) = window.window_handle().ok()?.as_raw() else { return None };
        let menu = muda::Menu::new();
        let mut items = Vec::new();
        for (text, choice) in [
            ("Open", WorldChoice::Open),
            ("Rename…", WorldChoice::Rename),
            ("Show in Finder", WorldChoice::ShowInFinder),
            ("Remove from Hub", WorldChoice::Remove),
        ] {
            if choice == WorldChoice::Remove {
                menu.append(&PredefinedMenuItem::separator()).ok()?;
            }
            let item = MenuItem::new(text, true, None);
            menu.append(&item).ok()?;
            items.push((item.id().clone(), choice));
        }
        // SAFETY: the view is this window's own NSView, alive for the whole call; the menu runs
        // modally on the main thread and returns once it closes.
        let chosen = unsafe { menu.show_context_menu_for_nsview(handle.ns_view.as_ptr(), None) };
        if !chosen {
            return None;
        }
        // The item's event is sent before the menu returns; take it here, before the menu
        // bar's own poll could drop it as not one of its own.
        let mut choice = None;
        while let Ok(e) = MenuEvent::receiver().try_recv() {
            if let Some((_, c)) = items.iter().find(|(id, _)| *id == e.id) {
                choice = Some(*c);
            }
        }
        choice
    }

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
            let menu_edit = Submenu::new("Edit", true);
            let mut items = Vec::new();
            for &c in file {
                let (text, key) = match c {
                    MenuCommand::NewWindow => {
                        ("New Window", Some(Accelerator::new(cmd | Modifiers::SHIFT, Code::KeyN)))
                    }
                    MenuCommand::NewWorld => ("New World", Some(Accelerator::new(cmd, Code::KeyN))),
                    MenuCommand::AddFolder => ("Import…", Some(Accelerator::new(cmd, Code::KeyO))),
                    MenuCommand::Rename => ("Rename…", None),
                    MenuCommand::Remove => ("Remove from Hub", Some(Accelerator::new(cmd, Code::Backspace))),
                    MenuCommand::Undo => ("Undo", Some(Accelerator::new(cmd, Code::KeyZ))),
                };
                let item = MenuItem::new(text, true, key);
                items.push((item.id().clone(), c));
                match c {
                    MenuCommand::Undo => menu_edit.append(&item)?,
                    MenuCommand::Rename => {
                        menu_file.append(&PredefinedMenuItem::separator())?;
                        menu_file.append(&item)?;
                    }
                    _ => menu_file.append(&item)?,
                }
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
            if menu_edit.items().is_empty() {
                bar.append_items(&[&app, &menu_file, &window])?;
            } else {
                bar.append_items(&[&app, &menu_file, &menu_edit, &window])?;
            }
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
