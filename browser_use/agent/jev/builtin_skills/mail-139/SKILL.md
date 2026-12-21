---
name: mail-139
description: "139 Mail / China Mobile Mail (139邮箱, 中国移动邮箱, mail.10086.cn) — compose and send with font size, font family, links and lists; forward the first mail; read sent mail."
metadata:
  kind: site
  version: "4"
  status: verified
  sites: "mail.10086.cn, *.mail.10086.cn, mail.139.com"
  keywords: "139邮箱, 139 mail, 移动邮箱, 中国移动邮箱"
---

# 139邮箱

- It is a login wall only when the page says 请登录 / 扫码 AND there is no mail list at all; otherwise you are in the logged-in shell. If the hash is not a mail view (e.g. `#/diskMain`), switch it to `#/mailList?fid=1` once.

Use the mail skill for addressing, reading and forwarding messages. For formatted bodies, see rich-text-editor.

## Compose and send
- The text 写信 appears twice on the page — click by ref, not by text.
- 发给自己 / 当前邮箱: click the 发给自己 button; a complete `…@139.com` chip must appear. If the chip is incomplete, verify the full address against the active account before re-entering it.
- Subject is the input after 主 题：.
- Set 三号, 楷体 and other named fonts/sizes with the toolbar dropdowns. The site remaps inline styles; dropdown options appear only after opening.
- To use the toolbar link dialog, search the outline for 插入链接, select the display text if present, then click 插入链接. The dialog fields are 显示文字 and 链接到; accept with 确定.
- Send with the visible 发送; dismiss a 确定 / 继续发送 confirm once. It is sent only when the URL shows `#/sendSuccess`; otherwise fix what is missing (chip, confirm) — do not click 发送 repeatedly.

## Forward a mail
- Open the requested inbox row. If it opens a bill group, match the original row to the individual message before using 转发. The compose subject has an automatic Fw: prefix.
