//! Qwen3.5's chat template (the checkpoints' `chat_template.jinja`) for text
//! chats: ChatML without a reasoning-effort line, thinking only with
//! `enable_thinking` (the template ignores an effort), and earlier answers
//! without their reasoning.
//!
//! Tools, tool results, images and the developer role fail closed: the
//! Qwen3.5 tool format (`<function=...>` with `<parameter=...>` blocks) is not
//! rendered here, and the Jinja template itself refuses a developer message.

use crate::chat_template::{
    ChatTemplate, Content, ContentPart, MAX_RENDER_BYTES, Message, Role, TemplateError, ToolSpec,
    escape_data,
};

pub fn render(
    t: &ChatTemplate,
    messages: &[Message],
    tools: &[ToolSpec],
) -> Result<String, TemplateError> {
    if !tools.is_empty() {
        return Err(TemplateError::UnsupportedTool(
            "Qwen3.5 tools are not rendered; send the chat without tools".into(),
        ));
    }
    // The template reads `enable_thinking` alone; an effort changes nothing.
    let thinking = t.enable_thinking == Some(true);
    // The template's last query: the last user message that is not a
    // wrapped tool response.
    let mut last_query = None;
    for (i, m) in messages.iter().enumerate() {
        if m.role == Role::User {
            let text = text(&m.content)?;
            let text = text.trim();
            if !(text.starts_with("<tool_response>") && text.ends_with("</tool_response>")) {
                last_query = Some(i);
            }
        }
    }
    let Some(last_query) = last_query else {
        return Err(TemplateError::MessageShape("no user query".into()));
    };

    let mut out = String::new();
    for (i, m) in messages.iter().enumerate() {
        let content = text(&m.content)?;
        let content = content.trim();
        match m.role {
            Role::System if i == 0 => {
                out.push_str("<|im_start|>system\n");
                out.push_str(content);
                out.push_str("<|im_end|>\n");
            }
            Role::System => {
                return Err(TemplateError::MessageShape(
                    "a system message must be the first".into(),
                ));
            }
            Role::User => {
                out.push_str("<|im_start|>user\n");
                out.push_str(content);
                out.push_str("<|im_end|>\n");
            }
            Role::Assistant => {
                if !m.tool_calls.is_empty() {
                    return Err(TemplateError::UnsupportedTool(
                        "Qwen3.5 tool calls are not rendered".into(),
                    ));
                }
                let (reasoning, answer) = match &m.reasoning {
                    Some(r) => (escape_data(r).into_owned(), content),
                    None => split_thinking(content),
                };
                out.push_str("<|im_start|>assistant\n");
                if i > last_query {
                    out.push_str("<think>\n");
                    out.push_str(reasoning.trim());
                    out.push_str("\n</think>\n\n");
                }
                out.push_str(answer);
                out.push_str("<|im_end|>\n");
            }
            Role::Developer => {
                return Err(TemplateError::UnknownRole(
                    "developer (Qwen3.5 has no developer role)".into(),
                ));
            }
            Role::Tool => {
                return Err(TemplateError::UnsupportedTool(
                    "Qwen3.5 tool results are not rendered".into(),
                ));
            }
        }
        if out.len() > MAX_RENDER_BYTES {
            return Err(TemplateError::TooLarge {
                limit: MAX_RENDER_BYTES,
            });
        }
    }
    if t.add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
        out.push_str(if thinking {
            "<think>\n"
        } else {
            "<think>\n\n</think>\n\n"
        });
    }
    Ok(out)
}

/// Reasoning written into the answer's text, as the template splits it: what
/// comes before the first `</think>` (after its last `<think>`), and the
/// answer after the last `</think>`.
fn split_thinking(content: &str) -> (String, &str) {
    let Some((before, _)) = content.split_once("</think>") else {
        return (String::new(), content);
    };
    let before = before.trim_end_matches('\n');
    let reasoning = before.rsplit_once("<think>").map_or(before, |(_, r)| r);
    let answer = content
        .rsplit_once("</think>")
        .map_or(content, |(_, a)| a)
        .trim_start_matches('\n');
    (reasoning.trim_start_matches('\n').to_string(), answer)
}

fn text(content: &Content) -> Result<String, TemplateError> {
    let mut out = String::new();
    match content {
        Content::Empty => {}
        Content::Text(s) => out.push_str(&escape_data(s)),
        Content::Parts(parts) => {
            for part in parts {
                match part {
                    ContentPart::Text(s) => out.push_str(&escape_data(s)),
                    other => {
                        return Err(TemplateError::UnknownContentPart(format!(
                            "{other:?} (Qwen3.5 chats here are text-only)"
                        )));
                    }
                }
            }
        }
    }
    if out.len() > MAX_RENDER_BYTES {
        return Err(TemplateError::TooLarge {
            limit: MAX_RENDER_BYTES,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat_template::TemplateFamily;

    fn template() -> ChatTemplate {
        ChatTemplate {
            family: TemplateFamily::Qwen35,
            add_generation_prompt: true,
            ..ChatTemplate::default()
        }
    }

    #[test]
    fn what_the_template_refuses_fails_closed() {
        let user = Message::new(Role::User, "Hi");
        let dev = Message::new(Role::Developer, "Be exact.");
        assert!(matches!(
            render(&template(), &[dev, user.clone()], &[]),
            Err(TemplateError::UnknownRole(_))
        ));
        let late_system = Message::new(Role::System, "Late.");
        assert!(render(&template(), &[user.clone(), late_system], &[]).is_err());
        assert!(matches!(
            render(&template(), &[Message::new(Role::Assistant, "B")], &[]),
            Err(TemplateError::MessageShape(_))
        ));
        let tool = Message::new(Role::Tool, "42");
        assert!(matches!(
            render(&template(), &[user, tool], &[]),
            Err(TemplateError::UnsupportedTool(_))
        ));
    }

    #[test]
    fn only_enable_thinking_opens_the_reasoning() {
        let user = [Message::new(Role::User, "Hi")];
        let mut t = template();
        let off = "<think>\n\n</think>\n\n";
        assert!(render(&t, &user, &[]).unwrap().ends_with(off));
        t.reasoning_effort = Some(crate::chat_template::ReasoningEffort::High);
        assert!(render(&t, &user, &[]).unwrap().ends_with(off));
        t.enable_thinking = Some(true);
        assert!(
            render(&t, &user, &[])
                .unwrap()
                .ends_with("assistant\n<think>\n")
        );
    }

    #[test]
    fn reasoning_written_into_the_answer_is_split_as_the_template_does() {
        let (r, a) = split_thinking("<think>\nfirst\n</think>\n\nanswer");
        assert_eq!((r.as_str(), a), ("first", "answer"));
        let (r, a) = split_thinking("plain");
        assert_eq!((r.as_str(), a), ("", "plain"));
    }
}
