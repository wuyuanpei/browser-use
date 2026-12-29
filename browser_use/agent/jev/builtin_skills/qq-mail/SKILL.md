---
name: qq-mail
description: "QQ Mail (QQ邮箱, wx.mail.qq.com) — compose and send with formatted body, links and in-mail 日程; reply / forward; search mail incl. 近7天; read the 已发送 folder; star / unstar a mail."
metadata:
  kind: site
  version: "5"
  status: verified
  sites: "mail.qq.com, *.mail.qq.com"
  keywords: "qq邮箱, qqmail, qq mail, QQ邮箱"
---

# QQ邮箱

Entry: `https://wx.mail.qq.com/`. The folder list at `…/home/index…#/list/…` confirms login. A blank or loading `login_jump.html` may redirect. Wait and recheck. If it stays blank, report loading unresolved. For a stable login screen without folders (扫码登录, 未登录 or a sign-in form), use agent_request_takeover. A missing mail row says nothing about login.

Use the mail skill for addressing, reading and forwarding messages. For formatted bodies, see rich-text-editor.

## Compose (写信)
- Click 写信; the route becomes `#/compose` with 收件人, 主题 and the body (输入正文).
- "发给我自己 / 当前QQ邮箱": the account address is shown in the page header — read it there. Never take an address from a mail row, never ask the user for it.
- QQ opens a contact popup after typing. Press Enter or pick the matching suggestion to commit the address.
- For a toolbar hyperlink, open 插入 in the compose toolbar and choose the menu item labelled 链接. The dialog has separate 文本 and 链接 fields. Check both before 确定. For other unlabelled icons use the labelled toolbar screenshot if needed.
- 日程: in the compose toolbar, right after 导入文档. If it is not there, open the editing toolbar's 更多 — NOT the 更多 in the action row next to 发送. A 新建日程 editor opens with the title input already focused; finish with 确定 / 保存.
- Use 发送 in the compose action row. QQ can ask 你的邮件没有填写主题 / 你确定继续发送; confirm once if a blank subject is intended. Check for a success notice or compose closing without an address error.

## Reply / forward
The reader toolbar contains separate 回复, 回复全部 and 转发 controls.

## Search
The top 搜索 control is lazy: click it, then fill and press Enter. Under a result row, the digest / URL line is that row's preview, not another mail. 近7天: rows are newest first — stop at the first date outside the window. 下一封 moves to the next result only while a mail is open.

## Reading 已发送
Rows follow a date group header such as 今天 (N 封). Open the subject row. The account above the 收件人 line is the sender.

## Star (星标)
Use 标记为 in the opened mail's reader toolbar; its menu lists 星标邮件 / 取消星标 next to 未读邮件, 广告邮件, 新建标签. Seeing 星标邮件 there means the mail is currently NOT starred; 取消星标 means it is. Do not click the left sidebar 星标邮件 — that is a folder. "标记星标再取消" is two separate actions in that order, even if the first is already satisfied.
