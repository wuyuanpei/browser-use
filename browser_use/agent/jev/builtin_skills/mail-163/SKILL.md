---
name: mail-163
description: "163 / NetEase Mail (163邮箱, 网易邮箱, mail.163.com) — compose and send incl. 发给自己, 特大 font, links, 日程邀请; forward; 红旗 flag / unflag; read mail from the folder and order requested by the user."
metadata:
  kind: site
  version: "3"
  status: verified
  sites: "mail.163.com, *.mail.163.com, mail.126.com"
  keywords: "163邮箱, 163 mail, 网易邮箱, 163, 126邮箱"
---

# 163邮箱

Logged in = URL `…/js6/main.jsp?sid=…`. A URL with `login` / `passport`, or only QR / password controls with no folders = login wall → agent_request_takeover. The welcome page (`#module=welcome`) is a normal logged-in state.

Use the mail skill for addressing, reading and forwarding messages. For formatted bodies, see rich-text-editor.

## Compose
- The button label is 「写 信」 with a space in the middle.
- 发给自己: the account in the page header is MASKED (`138****0000@163.com`) — that string, with or without the stars, is an invalid address and sending fails with 账号不存在. The real address is on the compose page's 发件人 line, inside `<…>`, e.g. `发件人：示例用户<demo163@163.com>`. Copy it completely.
- Recipient goes into 收件人地址输入框 (not the 查找联系人 search). It counts only once it is a chip and the input is empty again; "没有符合条件的联系人" means it did not take — retype and press Enter.
- The body is an iframe editor: browser_fill with format "rich". The font-size menu only has px values up to 48, so 特大 = `font-size:48px`. Insert links with the toolbar's link function when the task asks for a link, not as plain text.
- 日程邀请: one click expands an inline form in the same page — there is no 确定 / 保存. It is attached once the link text turns into 删除日程邀请. Fill start date, start time, end date, end time (`YYYY-MM-DD`, `HH:MM`) and 地点; the form re-renders after each field, so read it again before the next one. Work out "第二天晚上8点、持续半小时" from the current date first.

## 红旗
设为红旗 is a toggle whose label may not change, so neither the label nor the 标记为 menu proves the state — trust the click effect. 标记后再取消 = exactly two clicks; never add a third "check" click.

## Reading mail in the requested scope
Open the mail row itself. 下一封 advances one message even when adjacent subjects match. The visible reader uses 邮件标题, 收件人 and 时 间; previous readers can remain hidden in the DOM. Read the body iframe belonging to the visible reader.
