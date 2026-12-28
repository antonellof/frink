//! The library example from the README:
//! `cargo run --release -p frink-inference --example generate -- model.gguf "Hello"`

use std::io::Write;
use std::ops::ControlFlow;

use frink_inference::{GenerateOptions, Message, Model};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("usage: generate MODEL.gguf [PROMPT]")?;
    let prompt = args.next().unwrap_or_else(|| "Hello".into());

    let model = Model::load(path)?;
    let options = GenerateOptions::default().max_tokens(128);
    let answer = model.chat_stream(&[Message::user(prompt)], &options, |text| {
        print!("{text}");
        let _ = std::io::stdout().flush();
        ControlFlow::Continue(())
    })?;
    println!("\n[{} tokens]", answer.generated_tokens);
    Ok(())
}
