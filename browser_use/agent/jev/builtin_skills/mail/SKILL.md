---
name: mail
description: "Webmail across providers — address and send messages, read a requested folder, reply or forward the correct original, and check delivery or draft status."
metadata:
  kind: flow
  version: "1"
  status: verified
  keywords: "邮箱, 邮件, 写信, 收件人, 收件箱, 未读邮件, 转发, 已发送, 草稿, webmail, inbox, recipient, forward"
---

# Webmail

## Compose and deliver
- Use the active account's full address for a message to yourself. In a recipient field that creates address chips, confirm the suggestion or press Enter and check the chip's complete address.
- For formatted body text use rich-text-editor. Add any requested calendar invitation through the mail's event control and check the attached event before sending.
- After the last edit check the recipients, subject and requested body features in the current draft. If an edit could have replaced a link or formatting, verify it again in the editor. Send once when requested and check the sent confirmation or the matching message in Sent. For scheduled mail verify the scheduled time; for a draft stop at the requested draft state.

## Read messages in a folder
- Use the requested folder, order and filters. For a request about unread messages, capture the unread count and target rows before opening messages if opening them marks them read.
- Open the target row and match its subject, sender, time or message ID to the visible reader. Read the requested fields from that message's header and body. A quoted header belongs to the quoted mail. Confirm an empty body in the current reader before reporting it empty.

## Reply or forward
- Identify the original in the requested folder and order. Open that message's reply or forward action and check the quoted subject, sender or message ID against the original before adding recipients or sending.
- Keep the original quote when adding text above it. Apply the requested draft, scheduled or send action to this compose view.
