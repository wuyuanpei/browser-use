---
name: rich-text-editor
description: "Write formatted content (bold, italic, lists, links) into a rich text editor such as a mail body, post editor or article editor."
metadata:
  kind: flow
  version: "5"
  status: verified
  keywords: "加粗, 斜体, 富文本, 超链接, 插入链接, 编辑器, 文章, 排版, 列表, 字体, 字号, 颜色, 橙色, 红色, bold, italic, rich text, editor"
---

# Writing into a rich text editor

## Write and verify formatted content

1. Locate the editable body in the outline. If a read returns only an iframe tag, inspect its current inner editor before deciding whether to edit.
2. For a new body, write the requested content and formatting together. Use a specific editor control when the user asks for it. Example rich fill:
   `browser_fill({"ref":"<editor ref>","format":"rich","value":"<p><strong><em>Heading</em></strong></p><ul><li>Item</li></ul>"})`
   - Nested styles are nested tags: `<strong><em>text</em></strong>`.
   - Paragraphs `<p>`, lists `<ul><li>`, links `<a href="…">`.
   - "mode": "append" adds to existing content instead of replacing it.
3. To format part of existing text, select the phrase with `browser_select_text({"ref": "<editor ref>", "phrase": "<exact text>"})`, then click the toolbar control for that format. The click's effect shows the control turning on (`pressed "false" → "true"`). To insert text at an exact spot, select the neighbouring phrase with `"collapse": "end"` (or `"start"`) and then `browser_fill` with no ref (it types at the caret).
4. Toolbars are often a row of icons without visible text. Use their names, `title=` and `hint=` in the snapshot; a targeted browser_snapshot query can find a named control outside the viewport. If they remain ambiguous and browser_screenshot is available, ask a concrete visual question, e.g. `browser_screenshot({"question":"Which toolbar ref inserts a hyperlink?","mark_refs":["<toolbar ref>"]})` in question mode. It reads the whole visible viewport; mark_refs adds labels, not a cropped or enlarged image. Follow the current tool schema in inline-image mode. Size and colour pickers usually open a menu; some open on hover (browser_hover) rather than on click.
5. For a toolbar hyperlink, include the intended display text in the initial body, with all surrounding content already in place. Select exactly the display text (keep the range selected), then open the link control. If a rich fill kept the text but dropped its href, use that same range. In the dialog check the display text and destination before confirming.
6. If an insertion changes surrounding content, inspect the resulting markup before the next edit. For a newly composed, fully known text-only draft with reproducible HTML formatting and links, a single rich fill on the editor ref can restore the complete intended markup after the requested control has been used. Preserve quotes, embedded objects and user-authored content with a local edit when a full replacement would lose them. A fill at the caret uses plain text.
7. Check the editor after the last change that could affect the requested formatting. For a clickable link verify its destination; for a formatted list verify list items in an ol/ul or the editor’s list state.
8. Use the latest edit result when it contains this evidence. If it only reports keystrokes or a previous value, read the current formatted content before publishing or sending.

## Chinese 字号 → CSS size

A 字号 name is a point size, not a pixel count: 小三 = 15pt. `1pt = 4/3 px`, so write either the pt value
(`font-size:15pt`) or its true px equivalent (`font-size:20px`). Never carry the number straight into `px`:
`font-size:15px` is smaller than 小四 — it is not 小三, and it is 25% short.

| 字号 | pt | px (rounded) |
|---|---|---|
| 初号 | 42 | 56 |
| 小初 | 36 | 48 |
| 一号 | 26 | 35 |
| 小一 | 24 | 32 |
| 二号 | 22 | 29 |
| 小二 | 18 | 24 |
| 三号 | 16 | 21 |
| 小三 | 15 | 20 |
| 四号 | 14 | 19 |
| 小四 | 12 | 16 |
| 五号 | 10.5 | 14 |
| 小五 | 9 | 12 |
