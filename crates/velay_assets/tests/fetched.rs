//! Files that come from a fetcher, as in a browser. (A test of its own: the fetcher is the whole
//! process's.)

use std::io::ErrorKind;
use std::path::Path;
use velay_assets::{lost, put, read, set_fetcher};

#[test]
fn a_file_is_waited_for_until_it_comes_or_is_lost() {
    let asked = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let list = asked.clone();
    set_fetcher(move |p| list.lock().unwrap().push(p.to_path_buf()));
    let (comes, never) = (Path::new("nowhere/comes.ogg"), Path::new("nowhere/never.ogg"));
    let why = |p: &Path| read(p).unwrap_err().kind();
    assert_eq!((why(comes), why(never)), (ErrorKind::WouldBlock, ErrorKind::WouldBlock));
    put(comes, vec![1, 2]);
    lost(never);
    assert_eq!(read(comes).unwrap(), [1, 2]);
    assert_eq!((why(never), why(never)), (ErrorKind::NotFound, ErrorKind::NotFound));
    assert_eq!(*asked.lock().unwrap(), [comes, never], "each is asked for once");
    // It came after all.
    put(never, vec![3]);
    assert_eq!(read(never).unwrap(), [3]);
}
