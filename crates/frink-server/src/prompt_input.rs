//! What a generation prefills: text the tokenizer turns into ids, or
//! ids a route has already assembled.
//!
//! Every generating route hands the decode TEXT, and the decode
//! tokenizes it with `parse_special` and a BOS where the vocabulary adds
//! one (`tokenize_input_prompts(..., true, true)` upstream). llama.cpp's
//! `/infill` is the one route that cannot: its prompt is FIM control
//! tokens between pieces tokenized separately and WITHOUT
//! `parse_special` (`format_prompt_infill`), and no text re-tokenizes to
//! that sequence: a merge across a piece boundary, or a prefix that
//! happens to spell `<|fim_prefix|>`, would give different ids. So the
//! prompt is a parameter of the one decode path rather than a second
//! path that takes ids.
//!
//! A chat prompt that holds an image (docs/plans/multimodal.md, step
//! 5b) is text with a marker where the image goes, and the decoded
//! image beside it ([`RenderedPrompt::media`]). The decode turns that
//! into chunks of ids and projector rows ([`Prompt::Media`],
//! `crate::media::chunks`), which is the one shape `generate::generate`
//! prefills an image from.

use std::sync::Arc;

use frink_models::mmproj::preprocess::RgbImage;
use frink_models::ImageId;

use crate::media::MediaPrompt;
use frink_models::tokenizer::{prepend_bos, SpecialTokens};
use frink_models::TextTokenizer;

/// A generation's prompt.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Prompt<'a> {
    /// Text, tokenized by the decode with `parse_special` and a BOS
    /// where this vocabulary adds one.
    Text(&'a str),
    /// Ids prefilled exactly as given, BOS included or not: the route
    /// that assembled them already decided.
    Ids(&'a [usize]),
    /// A chat template's render, tokenized like [`Prompt::Text`], which
    /// also knows where the template's generation prompt begins; or a
    /// `/completion` prompt with images (`crate::media::raw_prompt`).
    Chat(&'a RenderedPrompt),
    /// A chat render that holds an image, as `mtmd_tokenize` chunks it:
    /// BOS and text as ids, each image as its projector rows. Built by
    /// `crate::media::chunks`, never by a route.
    Media {
        rendered: &'a RenderedPrompt,
        media: &'a MediaPrompt,
    },
    /// Another prompt's last ids ([`Prompt::cut`]), with that prompt's
    /// generation prompt.
    Cut {
        ids: &'a [usize],
        generation_prompt: &'a str,
    },
}

/// What `truncate_prompt_tokens` left of a prompt, and its text, which is
/// what `echo` returns: after a cut the caller's own string is a prompt
/// the model never saw.
#[derive(Debug)]
pub(crate) struct CutPrompt {
    ids: Vec<usize>,
    pub(crate) text: String,
}

impl CutPrompt {
    /// `whole` with these ids in place of its own.
    pub(crate) fn of<'a>(&'a self, whole: Prompt<'a>) -> Prompt<'a> {
        Prompt::Cut {
            ids: &self.ids,
            generation_prompt: whole.generation_prompt(),
        }
    }
}

/// The last `k` of `ids`: `truncate_prompt_tokens`' rule.
pub(crate) fn last_tokens(ids: &[usize], k: usize) -> &[usize] {
    &ids[ids.len().saturating_sub(k)..]
}

/// The images of one request, decoded, and the marker that stands for
/// each of them in the prompt's text.
///
/// A chat request's marker is drawn for it (`crate::media::new_marker`),
/// as llama-server's `get_media_marker(false)` is, so a client's own text
/// cannot spell one. A `/completion` client writes the process's own
/// (`crate::media::server_marker`).
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct RequestMedia {
    pub(crate) marker: String,
    images: Vec<RgbImage>,
    /// Each image's file, as [`crate::media::LoadedImage`] hashed it.
    files: Vec<ImageId>,
}

impl RequestMedia {
    pub(crate) fn new(marker: String, loaded: Vec<crate::media::LoadedImage>) -> Self {
        let (images, files) = loaded.into_iter().map(|l| l.into_parts()).unzip();
        RequestMedia {
            marker,
            images,
            files,
        }
    }

    pub(crate) fn images(&self) -> &[RgbImage] {
        &self.images
    }

    pub(crate) fn files(&self) -> &[ImageId] {
        &self.files
    }
}

/// A chat prompt as the template rendered it, and where in it the
/// generation prompt begins: what the template appended after the last
/// message (llama.cpp's `generation_prompt`, `common/chat.cpp:1124-1144`),
/// or, for a continued message, the tail written in its place
/// (`chat-auto-parser-generator.cpp:45-62`).
///
/// Kept apart from the text because only that tail says whether the
/// template opened a reasoning block. A `<think>` in a user or system
/// message is conversation, and the whole prompt cannot tell the two
/// apart. Deliberately not `Deref<Target = str>`: a route that hands
/// on the bare text must say so with [`Self::text`], so none can drop
/// the boundary by accident.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RenderedPrompt {
    text: String,
    generation_at: usize,
    /// Where the text of a continued message begins, past the opener of
    /// its thought.
    continued_at: Option<usize>,
    media: Option<Arc<RequestMedia>>,
}

impl RenderedPrompt {
    /// `generation_at` is clamped to the text and to a char boundary
    /// below it, so a caller's arithmetic cannot make the tail panic.
    pub(crate) fn new(text: String, generation_at: usize) -> Self {
        let generation_at =
            crate::policy::detokenize::floor_char_boundary(&text, generation_at.min(text.len()));
        RenderedPrompt {
            text,
            generation_at,
            continued_at: None,
            media: None,
        }
    }

    /// The same render, whose text from `at` on is a message the model
    /// continues.
    pub(crate) fn with_continued(self, at: usize) -> Self {
        debug_assert!(at >= self.generation_at && self.text.is_char_boundary(at));
        RenderedPrompt {
            continued_at: Some(at),
            ..self
        }
    }

    /// The generation prompt in two: what stands before the model's reply,
    /// and the part of that reply the client wrote, when it continues one.
    pub(crate) fn reply_parts(&self) -> (&str, Option<&str>) {
        match self.continued_at {
            Some(at) => (&self.text[self.generation_at..at], Some(&self.text[at..])),
            None => (self.generation_prompt(), None),
        }
    }

    /// The same render, holding `media`'s images at its markers.
    pub(crate) fn with_media(self, media: Option<RequestMedia>) -> Self {
        RenderedPrompt {
            media: media.map(Arc::new),
            ..self
        }
    }

    /// The images this prompt holds, when it holds any.
    pub(crate) fn media(&self) -> Option<&RequestMedia> {
        self.media.as_deref()
    }

    /// The whole prompt.
    pub(crate) fn text(&self) -> &str {
        &self.text
    }

    /// What the template appended after the last message.
    pub(crate) fn generation_prompt(&self) -> &str {
        &self.text[self.generation_at..]
    }

    /// Byte offset of [`Self::generation_prompt`] in [`Self::text`].
    pub(crate) fn generation_at(&self) -> usize {
        self.generation_at
    }

    pub(crate) fn into_text(self) -> String {
        self.text
    }
}

impl<'a> Prompt<'a> {
    /// Keeps the prompt's last `k` tokens, or `None` when it has no more
    /// than that.
    ///
    /// Done once, in `run_generation_emit`, before anything is priced or
    /// prefilled, so every loop and every store sees only the prompt that
    /// is answered.
    pub(crate) fn cut<T: TextTokenizer + ?Sized>(
        self,
        tokenizer: &T,
        bos_id: Option<usize>,
        k: usize,
    ) -> Option<CutPrompt> {
        let ids = self.tokens(tokenizer, bos_id);
        let kept = last_tokens(&ids, k);
        (kept.len() < ids.len()).then(|| CutPrompt {
            ids: kept.to_vec(),
            text: tokenizer.decode(kept),
        })
    }

    /// The ids the decode prefills.
    pub(crate) fn tokens<T: TextTokenizer + ?Sized>(
        self,
        tokenizer: &T,
        bos_id: Option<usize>,
    ) -> Vec<usize> {
        match self {
            Prompt::Text(text) => {
                let mut tokens = tokenizer.encode(text, SpecialTokens::Parse);
                prepend_bos(&mut tokens, bos_id);
                tokens
            }
            Prompt::Chat(rendered) => Prompt::Text(rendered.text()).tokens(tokenizer, bos_id),
            Prompt::Ids(ids) | Prompt::Cut { ids, .. } => ids.to_vec(),
            // The text ids only, BOS included: what the repetition
            // penalties and the stop machinery read. The cache holds the
            // image rows too, which [`Self::media`] carries.
            Prompt::Media { media, .. } => media.ids.clone(),
        }
    }

    /// Whether it is a render with images still to be made chunks of.
    pub(crate) fn holds_images(self) -> bool {
        matches!(self, Prompt::Chat(rendered) if rendered.media().is_some())
    }

    /// What an image prompt prefills, or `None` for a prompt of text or
    /// ids.
    pub(crate) fn media(self) -> Option<&'a MediaPrompt> {
        match self {
            Prompt::Media { media, .. } => Some(media),
            _ => None,
        }
    }

    /// The generation prompt, for the two checks that read it: whether
    /// the template already opened a reasoning block, which arms a
    /// reasoning budget and counts reasoning tokens.
    ///
    /// A raw text prompt went through no template, so all of it is what
    /// the caller put before the model's first token; only the chat
    /// routes resolve a reasoning format, and they pass
    /// [`Prompt::Chat`]. Empty for an id prompt. That is not a guess
    /// about what the ids say: `run_generation_emit` refuses an id
    /// prompt that carries a reasoning format or budget, so neither
    /// check is reached with one.
    pub(crate) fn generation_prompt(self) -> &'a str {
        match self {
            Prompt::Text(text) => text,
            Prompt::Chat(rendered) | Prompt::Media { rendered, .. } => rendered.generation_prompt(),
            Prompt::Cut {
                generation_prompt, ..
            } => generation_prompt,
            Prompt::Ids(_) => "",
        }
    }

    pub(crate) fn is_ids(self) -> bool {
        matches!(self, Prompt::Ids(_))
    }
}

impl<'a> From<&'a str> for Prompt<'a> {
    fn from(text: &'a str) -> Self {
        Prompt::Text(text)
    }
}

impl<'a> From<&'a String> for Prompt<'a> {
    fn from(text: &'a String) -> Self {
        Prompt::Text(text)
    }
}

impl<'a> From<&'a RenderedPrompt> for Prompt<'a> {
    fn from(rendered: &'a RenderedPrompt) -> Self {
        Prompt::Chat(rendered)
    }
}

impl<'a> From<&'a Vec<usize>> for Prompt<'a> {
    fn from(ids: &'a Vec<usize>) -> Self {
        Prompt::Ids(ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ServerTokenizer;

    /// Text is tokenized and given its BOS. Ids are taken as they are:
    /// the route that assembled them decided whether a BOS belongs.
    ///
    /// Sabotage: prepend the BOS to an id prompt too; this goes red.
    #[test]
    fn text_gets_a_bos_and_ids_are_prefilled_verbatim() {
        let tok = ServerTokenizer::Byte;
        assert_eq!(Prompt::Text("ab").tokens(&tok, Some(1)), vec![1, 97, 98]);
        let ids = vec![200, 97];
        assert_eq!(Prompt::from(&ids).tokens(&tok, Some(1)), vec![200, 97]);
        assert!(Prompt::from(&ids).is_ids());
        assert_eq!(Prompt::from(&ids).generation_prompt(), "");
    }
}
