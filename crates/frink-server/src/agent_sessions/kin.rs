//! The programs that an agent's program has started, so that they end with
//! it.
//!
//! pi gives each command a session and a process group of its own, so its
//! own group is not enough. Two things find the others: the program's word
//! for each group it makes ([`Kin::told`]), which also holds for a command
//! that was over in a moment and left something behind, and a look at the
//! process table twice a second, for groups made further down.
//!
//! A group is signalled only while it is surely one of those. The table is
//! read right before: a group that is empty is forgotten, and so is one
//! whose first process is not the one it had (by its start time), since then
//! the number belongs to somebody else.
//!
//! What still escapes: a process that makes a group of its own and whose
//! parent ends, both between two looks; one that runs as another user; and
//! one started for the agent by a program that was there before (`at`,
//! `launchctl`, a container's daemon). When the server itself is killed at
//! once (SIGKILL), nobody ends what runs in the background.

use libc::pid_t;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct One {
    pid: pid_t,
    parent: pid_t,
    group: pid_t,
    session: pid_t,
    /// When it started, in the system's own unit.
    born: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Group {
    id: pid_t,
    /// The start of the process the group is named after. `None` when that
    /// one was over already: no other can have its place in this group.
    born: Option<u64>,
}

pub(super) struct Kin {
    root: pid_t,
    root_born: u64,
    root_session: pid_t,
    /// The server's own.
    ours: pid_t,
    groups: Vec<Group>,
}

impl Kin {
    /// For a child that leads a group of its own and was not yet waited for.
    pub(super) fn of(root: pid_t) -> Self {
        let seen = table().and_then(|all| all.into_iter().find(|one| one.pid == root));
        // SAFETY: takes nothing and cannot fail.
        let ours = unsafe { libc::getpgrp() };
        Kin {
            root,
            root_born: seen.map_or(0, |one| one.born),
            root_session: seen.map_or(0, |one| one.session),
            ours,
            groups: vec![Group {
                id: root,
                born: seen.map(|one| one.born),
            }],
        }
    }

    /// The program says it has just started `pid` in a group of its own.
    pub(super) fn told(&mut self, pid: pid_t) {
        let Some(all) = table() else { return };
        self.take_word(pid, &all);
        self.look_at(&all);
    }

    fn take_word(&mut self, pid: pid_t, all: &[One]) {
        if pid <= 1 || pid == self.ours || self.has(pid) {
            return;
        }
        let root_lives = all.iter().any(|one| self.is_root(one));
        let first = all.iter().find(|one| one.pid == pid);
        // pi makes each a session. When the first is over, what it left is
        // still in it.
        let own_session = all
            .iter()
            .filter(|one| one.group == pid || one.pid == pid)
            .all(|one| one.session == pid && one.born >= self.root_born);
        let from_root = first.is_none_or(|first| first.parent == self.root || !root_lives);
        if own_session && from_root {
            self.groups.push(Group {
                id: pid,
                born: first.map(|one| one.born),
            });
        }
    }

    pub(super) fn look(&mut self) {
        if let Some(all) = table() {
            self.look_at(&all);
        }
    }

    fn has(&self, group: pid_t) -> bool {
        self.groups.iter().any(|known| known.id == group)
    }

    fn is_root(&self, one: &One) -> bool {
        one.pid == self.root && one.born == self.root_born
    }

    fn look_at(&mut self, all: &[One]) {
        self.groups.retain(|group| {
            let first = all.iter().find(|one| one.pid == group.id);
            let same = first.is_none_or(|one| group.born == Some(one.born));
            same && all.iter().any(|one| one.group == group.id)
        });
        // Everything below the program, or in a group that is known.
        let mut family: Vec<&One> = Vec::new();
        loop {
            let more: Vec<&One> = all
                .iter()
                .filter(|one| !family.contains(one))
                .filter(|one| {
                    self.is_root(one)
                        || self.has(one.group)
                        || family.iter().any(|kin| kin.pid == one.parent)
                })
                .collect();
            if more.is_empty() {
                break;
            }
            family.extend(more);
        }
        for one in &family {
            let id = one.group;
            if id <= 1 || id == self.ours || self.has(id) {
                continue;
            }
            // A process may join a group that others are in. It is ours when
            // nobody else is, or when it began as a session of ours.
            let alone = all
                .iter()
                .filter(|other| other.group == id)
                .all(|other| family.contains(&other));
            let own_session = one.session == id && id != self.root_session;
            if alone || own_session {
                let first = all.iter().find(|first| first.pid == id);
                self.groups.push(Group {
                    id,
                    born: first.map(|first| first.born),
                });
            }
        }
    }

    /// Whether any of them still runs.
    pub(super) fn left(&mut self) -> bool {
        self.look();
        !self.groups.is_empty()
    }

    pub(super) fn signal(&mut self, signal: libc::c_int) {
        let Some(all) = table() else { return };
        self.look_at(&all);
        for group in &self.groups {
            // SAFETY: takes two integers and touches no memory of ours. The
            // group was just seen to be one the program made, and it is
            // neither ours, nor 0, nor 1.
            unsafe { libc::killpg(group.id, signal) };
        }
    }
}

/// Every process that this user may see, but those that have ended.
#[cfg(target_os = "macos")]
fn table() -> Option<Vec<One>> {
    // SAFETY: with no buffer it only counts.
    let count = unsafe { libc::proc_listallpids(std::ptr::null_mut(), 0) };
    // Some may start between the two calls.
    let mut pids = vec![0 as pid_t; usize::try_from(count).ok()? + 256];
    let bytes = libc::c_int::try_from(std::mem::size_of_val(&pids[..])).ok()?;
    // SAFETY: it writes at most `bytes` bytes, the size of the buffer.
    let count = unsafe { libc::proc_listallpids(pids.as_mut_ptr().cast(), bytes) };
    pids.truncate(usize::try_from(count).ok()?);
    let all: Vec<One> = pids.into_iter().filter_map(one).collect();
    (!all.is_empty()).then_some(all)
}

#[cfg(target_os = "macos")]
fn one(pid: pid_t) -> Option<One> {
    const ZOMBIE: u32 = 5;
    // SAFETY: plain data that zero is a value of.
    let mut info: libc::proc_bsdinfo = unsafe { std::mem::zeroed() };
    let size = std::mem::size_of::<libc::proc_bsdinfo>() as libc::c_int;
    // SAFETY: it writes at most `size` bytes, the size of the struct.
    let wrote = unsafe {
        let info = (&raw mut info).cast();
        libc::proc_pidinfo(pid, libc::PROC_PIDTBSDINFO, 0, info, size)
    };
    if wrote != size || info.pbi_status == ZOMBIE {
        return None;
    }
    Some(One {
        pid,
        parent: info.pbi_ppid.try_into().ok()?,
        group: info.pbi_pgid.try_into().ok()?,
        // SAFETY: takes an integer. An error is -1, which is nobody's.
        session: unsafe { libc::getsid(pid) },
        born: info.pbi_start_tvsec * 1_000_000 + info.pbi_start_tvusec,
    })
}

/// Every process, but those that have ended.
#[cfg(target_os = "linux")]
fn table() -> Option<Vec<One>> {
    let entries = std::fs::read_dir("/proc").ok()?.flatten();
    let all: Vec<One> = entries
        .filter_map(|entry| {
            let pid = entry.file_name().to_str()?.parse().ok()?;
            from_stat(
                pid,
                &std::fs::read_to_string(entry.path().join("stat")).ok()?,
            )
        })
        .collect();
    (!all.is_empty()).then_some(all)
}

/// `/proc/<pid>/stat`. The name in it may hold spaces and brackets.
#[cfg(any(target_os = "linux", test))]
fn from_stat(pid: pid_t, stat: &str) -> Option<One> {
    let rest: Vec<&str> = stat.rsplit_once(')')?.1.split_whitespace().collect();
    let number = |i: usize| rest.get(i)?.parse::<u64>().ok();
    let id = |i: usize| rest.get(i)?.parse::<pid_t>().ok();
    if matches!(*rest.first()?, "Z" | "X") {
        return None;
    }
    Some(One {
        pid,
        parent: id(1)?,
        group: id(2)?,
        session: id(3)?,
        born: number(19)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// pid, parent, group, session, born
    fn p(pid: i32, parent: i32, group: i32, session: i32, born: u64) -> One {
        One {
            pid,
            parent,
            group,
            session,
            born,
        }
    }

    /// The server is 10, in the shell's session 5; the program is 20.
    fn kin() -> Kin {
        Kin {
            root: 20,
            root_born: 100,
            root_session: 5,
            ours: 10,
            groups: vec![Group {
                id: 20,
                born: Some(100),
            }],
        }
    }

    fn ids(kin: &Kin) -> Vec<pid_t> {
        kin.groups.iter().map(|group| group.id).collect()
    }

    const PI: One = One {
        pid: 20,
        parent: 10,
        group: 20,
        session: 5,
        born: 100,
    };

    #[test]
    fn groups_below_the_program_are_found_and_kept_when_their_first_is_gone() {
        let mut kin = kin();
        // A command, and one that it put in a session of its own.
        kin.look_at(&[PI, p(30, 20, 30, 30, 110), p(31, 30, 31, 31, 111)]);
        assert_eq!(ids(&kin), [20, 30, 31]);
        // The program and the command are gone, a child of each is left.
        kin.look_at(&[p(32, 1, 30, 30, 112), p(31, 1, 31, 31, 111)]);
        assert_eq!(ids(&kin), [30, 31]);
        kin.look_at(&[p(1, 0, 1, 1, 0)]);
        assert!(ids(&kin).is_empty());
    }

    #[test]
    fn a_group_of_others_is_never_one() {
        let mut kin = kin();
        let others = [
            PI,
            p(10, 5, 10, 5, 50),
            p(5, 1, 5, 5, 40),
            p(6, 5, 6, 5, 60),
            // A child of the program's that joined the group of 6, and one
            // that went back to the server's.
            p(33, 20, 6, 5, 120),
            p(34, 20, 10, 5, 121),
        ];
        kin.look_at(&others);
        assert_eq!(ids(&kin), [20]);
        // What the program says is held against the table too.
        for (pid, all) in [
            (6, &others[..]),
            (10, &others[..]),
            (1, &others[..]),
            (0, &others[..]),
            (-1, &others[..]),
            (50, &[PI, p(50, 5, 50, 50, 130)][..]),
            (40, &[PI, p(41, 1, 40, 5, 130)][..]),
            (40, &[PI, p(41, 1, 40, 40, 99)][..]),
        ] {
            kin.take_word(pid, all);
            assert_eq!(ids(&kin), [20], "{pid}");
        }
    }

    #[test]
    fn the_programs_word_holds_for_a_command_that_is_over() {
        let mut kin = kin();
        let all = [PI, p(41, 1, 40, 40, 130)];
        kin.look_at(&all);
        assert_eq!(ids(&kin), [20], "nothing shows whose it is");
        kin.take_word(40, &all);
        kin.look_at(&all);
        assert_eq!(ids(&kin), [20, 40]);
    }

    #[test]
    fn a_number_that_was_given_out_again_is_forgotten() {
        let mut kin = kin();
        kin.look_at(&[PI, p(30, 20, 30, 30, 110)]);
        kin.look_at(&[PI, p(30, 1, 30, 30, 500)]);
        assert_eq!(ids(&kin), [20]);
        kin.look_at(&[p(20, 1, 20, 20, 500), p(21, 20, 21, 21, 501)]);
        assert!(ids(&kin).is_empty());
    }

    #[test]
    fn linux_writes_a_process_like_this() {
        let stat = "41 (a) b) (c) S 1 40 39 0 -1 4 0 0 0 0 0 0 0 0 20 0 1 0 777 1 2";
        assert_eq!(from_stat(41, stat), Some(p(41, 1, 40, 39, 777)));
        assert_eq!(from_stat(41, &stat.replace(" S ", " Z ")), None);
    }

    #[test]
    fn this_process_is_in_the_table() {
        let me = std::process::id() as pid_t;
        let all = table().unwrap();
        let one = all.iter().find(|one| one.pid == me).unwrap();
        // SAFETY: neither takes a pointer.
        let (group, parent) = unsafe { (libc::getpgrp(), libc::getppid()) };
        assert_eq!((one.group, one.parent), (group, parent));
        assert!(one.born > 0);
    }
}
