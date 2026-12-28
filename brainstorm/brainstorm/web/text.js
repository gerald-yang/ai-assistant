// Models' text is untrusted: it becomes Markdown, and only harmless HTML gets through.

import { Marked } from "/web/vendor/marked.js";
import DOMPurify from "/web/vendor/purify.js";

const ESCAPES = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };

const marked = new Marked({
  gfm: true,
  breaks: true, // models end lines where they mean to
  walkTokens(token) {
    // An image would be fetched from wherever the model says, so it's a link.
    if (token.type === "image") {
      const text = token.text || token.href;
      Object.assign(token, { type: "link", text, tokens: [{ type: "text", raw: text, text }] });
    }
  },
  renderer: {
    // Vec<T> or <div> in a sentence is something to read, not HTML.
    html: ({ text }) => text.replace(/[&<>"']/g, (c) => ESCAPES[c]),
  },
});

DOMPurify.addHook("afterSanitizeAttributes", (node) => {
  if (node.tagName === "A") {
    node.setAttribute("target", "_blank");
    node.setAttribute("rel", "noopener noreferrer");
  }
});

const ALLOWED = {
  ALLOWED_TAGS: ["p", "br", "hr", "h1", "h2", "h3", "h4", "h5", "h6", "ul", "ol", "li", "a", "strong",
    "em", "del", "code", "pre", "blockquote", "table", "thead", "tbody", "tr", "th", "td"],
  ALLOWED_ATTR: ["href", "start"],
  ALLOW_DATA_ATTR: false,
  ALLOW_ARIA_ATTR: false,
  ALLOWED_URI_REGEXP: /^(https?|mailto):/i,
  RETURN_DOM_FRAGMENT: true,
};

export function markdown(text) {
  return DOMPurify.sanitize(marked.parse(text), ALLOWED);
}
