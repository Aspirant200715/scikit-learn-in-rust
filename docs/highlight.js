// Color only text nodes so copying a cell preserves its exact source.
function highlight(code) {
  const tokens = /"(?:\\.|[^"\\])*"|(?:\/\/|#).*$|\b(?:use|fn|let|mut|import|from|print|println|for|in|as|if|else|match)\b|\b[A-Z]\w*/gm;
  const source = code.textContent;
  let start = 0;
  code.replaceChildren();
  for (const match of source.matchAll(tokens)) {
    const token = match[0], part = document.createElement("span");
    part.className = token.startsWith('"') ? "string" : /^[A-Z]/.test(token) ? "type" :
      /^[a-z]/.test(token) ? "kw" : "comment";
    part.textContent = token;
    code.append(source.slice(start,match.index),part);
    start = match.index + token.length;
  }
  code.append(source.slice(start));
}
document.querySelectorAll("code.language-rust").forEach(highlight);
