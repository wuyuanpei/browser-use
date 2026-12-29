"""Detail overlays observed in the same script and CDP result as the normal viewport."""

# All DOM references stay in the Runtime result. CDP assigns their backend IDs outside the page.
OBSERVE_JS = r"""
	const readForeground = () => {
		if (centerEmbeddedOpaque || !vw || !vh) return;
		const modal = 'dialog[open],[role=dialog],[aria-modal=true]';
		const layers = new Map();
		for (const x of [.2, .5, .8]) for (const y of [.2, .5, .8]) {
			for (let e = document.elementFromPoint(vw * x, vh * y); e && e !== document.body; e = e.parentElement) {
				if (e === document.documentElement) break;
				const style = getComputedStyle(e);
				if (!e.matches(modal) && style.position !== 'fixed' && !(style.position === 'absolute' && +style.zIndex > 0)) continue;
				layers.set(e, (layers.get(e) || 0) + 1);
			}
		}
		let root, box;
		for (const [e, hits] of layers) {
			if (hits < 3 || e.closest('[inert],[aria-hidden=true]') || !visible(e)) continue;
			const rect = regionRect(e);
			if (!rect || (rect.right - rect.left) * (rect.bottom - rect.top) < .15 * vw * vh) continue;
			if (root) {
				if (!e.contains(root) && !root.contains(e)) return;
				if (e.matches(modal) && root.matches(modal)) return;
				if (root.matches(modal) || (!e.matches(modal) && e.contains(root))) continue;
			}
			root = e;
			box = rect;
		}
		if (!root || root.matches('[role=alertdialog]')) return;
		const onTop = (e, rect) => {
			const x = (Math.max(rect.left, box.left) + Math.min(rect.right, box.right)) / 2;
			const y = (Math.max(rect.top, box.top) + Math.min(rect.bottom, box.bottom)) / 2;
			return intersects([rect], box) && e.contains(document.elementFromPoint(x, y));
		};
		const inDetail = e => {
			const extra = e.closest('nav,aside,[role=navigation],[role=complementary],[inert],[aria-hidden=true]');
			return (!extra || extra === root || !root.contains(extra)) && visible(e);
		};
		const shown = e => inDetail(e) && onTop(e, e.getBoundingClientRect());
		if (Array.from(root.querySelectorAll(modal + ',iframe,frame,[role=alertdialog],input[type=password],input[autocomplete="one-time-code"]')).some(shown)) return;
		const ids = ['data-object-id','data-item-id','data-note-id','data-post-id','data-detail-id','data-modal-id']
			.map(key => root.getAttribute(key)).filter(Boolean);
		const localId = ids.length > 0;
		const queryIds = new URL(location.href).searchParams.getAll('modal_id');
		if (queryIds.length > 1) return;
		ids.push(...queryIds);
		if (new Set(ids).size > 1 || ids.some(id => !/^[\w.-]{1,128}$/.test(id))) return;
		const links = new Set();
		for (const a of root.querySelectorAll('a[rel~=canonical][href],a[rel~=bookmark][href]')) {
			if (a.origin === location.origin && a.pathname !== '/' && !a.search && !a.hash && shown(a)) links.add(a.pathname);
		}
		if (links.size > 1) return;
		const identity = ids.length ? 'id:' + ids[0] : links.size ? 'path:' + [...links][0] : null;
		const closeButtons = [];
		for (const e of root.querySelectorAll('button,[role=button],a[href],[aria-label],[title]')) {
			const label = e.getAttribute('aria-label') || e.title || e.innerText;
			if (!/^(?:关闭(?:弹窗|窗口|对话框|详情|面板)?|close(?: dialog| modal)?|dismiss|×|✕)$/i.test(label?.trim())) continue;
			if (!e.matches(':disabled,[aria-disabled=true],[aria-pressed],[aria-checked]') &&
				!e.closest('[role=toolbar],video,audio') && shown(e)) closeButtons.push(e);
		}
		const close = closeButtons.length === 1 ? closeButtons[0] : null;
		const scrollable = [centerElement, ...regionNodes].some(n => n && root.contains(n));
		const heading = Array.from(root.querySelectorAll('h1,h2,h3,h4,h5,h6,[role=heading]')).find(shown);
		if (!root.matches(modal) && !localId && !links.size && !(close && (heading || scrollable))) return;
		if (!identity && !(root.matches(modal) ? close || scrollable : close && scrollable)) return;

		const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
		const range = document.createRange(), content = [];
		let block, length = 0, node;
		while ((node = walker.nextNode()) && length < LIMIT) {
			const text = node.nodeValue.replace(/\s+/g, ' ').trim(), parent = node.parentElement;
			if (!text || !parent || parent.closest('script,style,noscript,template,svg,button,[role=button]')) continue;
			if (!inDetail(parent)) continue;
			range.selectNodeContents(node);
			if (!Array.from(range.getClientRects()).some(r => onTop(parent, r))) continue;
			let group = parent;
			while (group !== root && getComputedStyle(group).display === 'inline') group = group.parentElement;
			if (group === block) content[content.length - 1] += ' ' + text;
			else content.push(text);
			block = group;
			length += text.length + 1;
		}
		const body = content.join('\n').slice(0, LIMIT).toWellFormed();
		if (body.length < 20 || (!identity && content.length < 2) || body === heading?.innerText.trim()) return;
		const title = [root.getAttribute('aria-label'), heading?.innerText, content[0]].join(' ');
		if (/登录|扫码|授权|确认|验证码|隐私|同意|cookie|sign[ -]?in|log[ -]?in|consent|authorize|confirm/i.test(title)) return;
		if (/cookie|隐私政策|扫码登录|请登录|账号登录|验证码|同意并继续|授权登录|确认(?:操作|删除|提交|退出)|是否确认|\b(?:sign in|log in|authorize|confirm)\b/i.test(body)) return;
		const galleries = new Set();
		let hasVideo = false, largeImages = 0;
		for (const e of root.querySelectorAll('video,img')) {
			if (!shown(e)) continue;
			const rect = e.getBoundingClientRect();
			if (e.tagName === 'VIDEO') {
				if (rect.width >= 160 && rect.height >= 120) hasVideo = true;
			} else if (rect.width >= 200 && rect.height >= 200) {
				largeImages++;
				const group = e.closest('[aria-roledescription=carousel],ul,ol,[role=list]') || e.parentElement;
				if (group !== root && root.contains(group)) galleries.add(group);
			}
		}
		let gallerySize = 0;
		if (galleries.size === 1) {
			const [group] = galleries;
			const sources = Array.from(group.querySelectorAll('img')).filter(img => img.width >= 200 && img.height >= 200)
				.map(img => img.currentSrc || img.src).filter(Boolean);
			gallerySize = new Set(sources).size;
		}
		viewport.foregroundDiagnostics = {body, objectIdentity: identity, hasVideo, largeImages, gallerySize};
		return [root, close];
	};
	let foreground;
	try {
		foreground = readForeground();
	} catch {
		delete viewport.foregroundDiagnostics;
	}
	return [JSON.stringify({...viewport, regions}), centerElement, ...regionNodes, ...(foreground || [])];
})()
"""
