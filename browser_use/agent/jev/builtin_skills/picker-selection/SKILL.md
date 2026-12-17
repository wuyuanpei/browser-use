---
name: picker-selection
description: "Select a value in an opened dropdown, option panel, scrolling list, wheel picker, calendar or date/time picker; set a date range."
metadata:
  kind: flow
  version: "1"
  status: verified
  keywords: "日期, 时间, 日历, 下拉, 选择器, 级联, 多选, date, calendar, picker, dropdown, cascader, 时间段, 日期范围"
---

# Selecting from pickers

1. Open the picker by clicking the field, then call browser_snapshot. Pickers are usually mounted at the end of the page or in a dialog but shown inside the viewport, so they are listed in full; if the picker is not there, it is behind a folded "▸ [sN]" line — expand that line with browser_snapshot({"ref": "sN"}).
2. If the target option already has a ref, click it directly. In a long list (provinces, countries) whose option has no ref in what you were shown, click it by its text — browser_click({"text": "甘肃"}), or "appeared_text" inside browser_act — never work a ref out from its neighbours: refs are not sequential.
3. If it is not visible, scroll inside the picker's list (browser_scroll with the list ref), never the window, until it appears.
4. Dates (a site skill that says how its own date fields work takes precedence over this): if the date input is not marked `readonly` in the outline, type the date instead of paging the calendar — browser_fill the input with the value in the format the field shows (e.g. "2026-01-01"), then browser_press Enter to commit it. For a range, do the start input, then the end input, the same way. Check the value in the effect; only fall back to the calendar when the input is `readonly` or the typed value does not stick. Never press Escape on an open picker — it closes it and restores the old value.
5. Calendar route: read the shown year/month first. For a far target, click the year or month title to switch to the year/month grid and pick there. Otherwise compute how many arrow clicks are needed (shown 2026-03, target 2026-01 → 2 clicks on the previous-month arrow) and do exactly that many in one browser_act with repeated click steps (up to 20); re-check the shown value after each batch, never overshoot. If an arrow click closes the panel, something was covering it — re-open the panel and take a fresh snapshot before trying again.
6. Date range in the calendar: click the start date first, then the end date directly. Do not click the "end date" input in between.
7. Multi-select cascaders and trees show a checkbox next to each option (in the outline: `checkbox "<option>" unchecked`). Clicking the option text only expands or highlights it; tick its checkbox to select it. A selected value appears as a tag in the field.
8. If the picker needs 确定/OK/Apply, click it. Finish by checking that the field now shows the requested value (browser_read with the field ref).
9. If an action returns no_change twice, choose another control (other arrow, month header, scroll direction) instead of repeating.
