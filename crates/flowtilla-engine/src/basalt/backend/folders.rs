//! Conversation-folder rules for launched models: the folder half of the
//! Python `check_models` guard (`basalt @ 0db0a4faa, serve/server.py`
//! 526-541) and the pre-spawn heal of a model's conversation folder (a
//! deliberate divergence from
//! `basalt @ 0db0a4faa, serve/engine/modelfile.py` 107).

use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::os::unix::fs::DirBuilderExt;
use std::path::Path;

use crate::basalt::argv;

/// The engine words of one configured model, replica by replica: what the
/// Python reads through `svc.engine.spawn` (`serve/server.py` 538).
///
/// One entry per model, in config order, holding the engine words of each
/// of its replicas: a model without a pool has one replica, its own words
/// (Python's `pools.get(svc, [svc])`, P537), and a model without engine
/// words - the mock engine, `engine.spawn = (None, [])` - has one empty
/// replica.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelLaunches {
    /// The model's alias (`svc.model`): the identity this guard checks.
    pub alias: String,
    /// The engine words of each replica; `[]` for a model without words.
    pub replicas: Vec<Vec<String>>,
}

/// The folder half of `check_models` (P532-541, aliasless): two models may
/// not share a conversation folder, because each model's chats keep their
/// own budget on it.
///
/// A replica's folder counts when `--conversation-cache-dir` has a
/// non-empty value AND `(flag_value(.., "--conversation-cache-disk-mib")
/// or "0") != "0"` (P540) - a STRING compare on the words
/// [`crate::basalt::argv::flag_value`] reads: `"000"` counts, an empty
/// value is `"0"`, and both flags take their LAST word. The first model
/// to name a folder keeps it; replicas of one model may share their
/// folder. The first model to clash answers `Err` with the Python's exact
/// text (P541, the `ModelError` of P542).
///
/// # Errors
///
/// The exact text of P541 when a later model names a conversation folder
/// an earlier one already took.
pub fn check_conversation_folders(models: &[ModelLaunches]) -> Result<(), String> {
    let mut folders: HashMap<&str, &str> = HashMap::new();
    for model in models {
        for replica in &model.replicas {
            let Some(folder) = argv::flag_value(replica, "--conversation-cache-dir").filter(|dir| !dir.is_empty())
            else {
                continue;
            };
            let disk_mib = argv::flag_value(replica, "--conversation-cache-disk-mib")
                .filter(|value| !value.is_empty())
                .unwrap_or("0");
            if disk_mib == "0" {
                continue;
            }
            match folders.entry(folder) {
                Entry::Vacant(first) => {
                    first.insert(model.alias.as_str());
                }
                Entry::Occupied(first) => {
                    if *first.get() != model.alias {
                        return Err(format!(
                            "--config: {} and {} share the conversation folder {folder}: give each its own",
                            model.alias,
                            first.get()
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Make sure the conversation folder of one launch argv exists, before its
/// engine is spawned - a DELIBERATE divergence from
/// `basalt @ 0db0a4faa, serve/engine/modelfile.py` 107: the Python creates
/// the model's cache folder once, at router start, so a folder deleted
/// while the router runs fails every later load until a person recreates
/// it; here it heals on the next load instead. The spawn's own
/// `create_dir_all` of the LOG folder (`process/spawn.rs`) is the pattern.
///
/// A launch without a disk tier (the STRING rule of P540, the same as
/// [`check_conversation_folders`]) or without a non-empty
/// `--conversation-cache-dir` (the LAST word, like every `flag_value`) has
/// nothing to heal. Otherwise:
///
/// 1. a path that exists and is a directory ([`std::fs::metadata`], which
///    follows symlinks) is left exactly as it is - never chmod'ed;
/// 2. a path that exists and is NOT a directory (a file, or a symlink to a
///    non-directory) ends the start with an error that names the path -
///    never removed, never replaced;
/// 3. a missing path is created with `DirBuilder::new().recursive(true)
///    .mode(0o700)`;
/// 4. any io error (EACCES, a read-only filesystem, ...) ends the start
///    with an error naming the folder and the io error - never a panic,
///    never a silent skip.
///
/// # Errors
///
/// A text naming the path when it exists and is not a directory, or
/// naming the folder and the io error when the missing folder cannot be
/// inspected or created.
pub fn ensure_conversation_dir(words: &[String]) -> Result<(), String> {
    let disk_mib = argv::flag_value(words, "--conversation-cache-disk-mib")
        .filter(|value| !value.is_empty())
        .unwrap_or("0");
    if disk_mib == "0" {
        return Ok(());
    }
    let Some(folder) = argv::flag_value(words, "--conversation-cache-dir").filter(|dir| !dir.is_empty()) else {
        return Ok(());
    };
    let path = Path::new(folder);
    match std::fs::metadata(path) {
        Ok(meta) if meta.is_dir() => Ok(()),
        Ok(_) => Err(format!(
            "the conversation folder {folder} is not a directory: refuse to remove or replace it"
        )),
        Err(why) if why.kind() == std::io::ErrorKind::NotFound => std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(path)
            .map_err(|why| format!("cannot create the conversation folder {folder}: {why}")),
        Err(why) => Err(format!("cannot use the conversation folder {folder}: {why}")),
    }
}
