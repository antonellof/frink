//! What streamed text is safe to send now: the rule itself is shared
//! with every front end ([`frink_models::stop_strings`]).

pub use frink_models::stop_strings::{floor_char_boundary, stop_prefix_holdback};
