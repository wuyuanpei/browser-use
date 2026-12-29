---
name: jd-shopping
description: "JD.com (京东): search products, open product pages, read reviews and negative reviews."
metadata:
  kind: site
  version: "2"
  status: verified
  sites: "jd.com, *.jd.com"
  keywords: "jd, 京东"
---

# 京东 (JD)

- Search: fill the search box with browser_fill and `submit: true`. Do not click the 搜索 button; it changes periodically.
- Open a product: click the product title or the center of the product card, not the small empty link icon below it (that is usually the customer-service chat entry).
- Reviews: on the product page scroll to 大家评 and click 全部评价. For negative reviews select the 差评 tag. No 差评 tag or 100%好评 means there are no negative reviews.
- For positive reviews, select the 好评 filter and verify its active state. A 97%好评 summary alone gives no evidence of filtering.
