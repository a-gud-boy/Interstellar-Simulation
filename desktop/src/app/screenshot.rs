use std::path::PathBuf;

pub fn screenshot_dir() -> PathBuf {
    #[cfg(target_os = "macos")]
    {
        if let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty()) {
            return PathBuf::from(home).join("Pictures").join("Interstellar");
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Some(pic) = std::env::var_os("XDG_PICTURES_DIR").filter(|p| !p.is_empty()) {
            return PathBuf::from(pic).join("Interstellar");
        }
        let home = std::env::var("HOME").ok().filter(|h| !h.is_empty());
        let config_dir = std::env::var("XDG_CONFIG_HOME")
            .ok()
            .filter(|d| !d.is_empty())
            .map(PathBuf::from)
            .or_else(|| home.as_ref().map(|h| PathBuf::from(h).join(".config")));
        if let (Some(cfg), Some(home_str)) = (config_dir, home.as_deref())
            && let Ok(contents) = std::fs::read_to_string(cfg.join("user-dirs.dirs"))
        {
            for line in contents.lines() {
                let trimmed = line.trim();
                if trimmed.starts_with('#') {
                    continue;
                }
                if let Some(rest) = trimmed.strip_prefix("XDG_PICTURES_DIR=") {
                    let unquoted = rest.trim().trim_matches('"').trim_matches('\'');
                    let expanded = if let Some(sub) = unquoted.strip_prefix("$HOME") {
                        format!("{home_str}{sub}")
                    } else if let Some(sub) = unquoted.strip_prefix("${HOME}") {
                        format!("{home_str}{sub}")
                    } else {
                        unquoted.to_string()
                    };
                    if !expanded.is_empty() {
                        return PathBuf::from(expanded).join("Interstellar");
                    }
                }
            }
        }
        if let Some(home_str) = home {
            return PathBuf::from(home_str)
                .join("Pictures")
                .join("Interstellar");
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Some(profile) = std::env::var_os("USERPROFILE").filter(|p| !p.is_empty()) {
            return PathBuf::from(profile).join("Pictures").join("Interstellar");
        }
    }
    PathBuf::from("screenshots")
}
