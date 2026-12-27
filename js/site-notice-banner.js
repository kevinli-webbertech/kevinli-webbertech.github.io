// Site-wide disclosure banner explaining the YouTube-subscribe prompts used
// elsewhere on this site (the "Subscribe to Nebula Media" popup in
// latest-changes.js, and the course-content locker in content_locker.js).
//
// This is plain-language transparency, not a real subscription check: there
// is no way for client-side JavaScript to verify whether a visitor is
// actually subscribed to a YouTube channel without Google OAuth consent, so
// this banner only discloses what the site stores locally and is honest
// about that limitation.
(function () {
  'use strict';

  // Never show a second copy inside an embedded frame (e.g. the Notices
  // iframe on index.html), matching the convention in latest-changes.js.
  if (window.self !== window.top) return;

  var ackKey = 'site-notice-ack';
  var pendingAttr = 'data-site-notice-pending';

  function hasAcknowledged() {
    try { return window.sessionStorage.getItem(ackKey) === '1'; }
    catch (_) { return false; }
  }

  // Publish the banner height as a CSS variable and reserve matching
  // space at the bottom of the page. Floating elements (e.g. the red
  // YouTube Subscribe button on the Investment page) can then sit above
  // the banner instead of being hidden behind it, and the footer is not
  // obscured while the banner is up. Cleared on acknowledgement.
  function syncBannerHeight(banner) {
    var h = banner ? banner.offsetHeight : 0;
    document.documentElement.style.setProperty('--site-notice-height', h + 'px');
    document.body.style.paddingBottom = h ? h + 'px' : '';
  }

  function showBanner() {
    if (hasAcknowledged() || document.getElementById('site-notice-banner')) return;

    var style = document.createElement('style');
    style.textContent =
      '#site-notice-banner{position:fixed;inset-block-end:0;inset-inline:0;z-index:1000;' +
      'display:flex;flex-wrap:wrap;gap:.75rem;align-items:center;justify-content:space-between;' +
      'max-height:min(40vh,9rem);overflow-y:auto;' +
      'background:#1c2733;color:#fff;padding:.6rem 1rem;font:14px/1.45 system-ui,"Segoe UI",sans-serif;' +
      'box-shadow:0 -2px 10px rgba(0,0,0,.25)}' +
      '#site-notice-banner p{margin:0;flex:1 1 20rem}' +
      '#site-notice-banner button{flex:0 0 auto;background:#1f6fb2;color:#fff;border:0;' +
      'border-radius:.35rem;padding:.45rem 1.1rem;font:inherit;font-weight:600;cursor:pointer}' +
      '#site-notice-banner button:hover{background:#185a92}' +
      '#site-notice-banner button:focus-visible{outline:3px solid #fff;outline-offset:2px}' +
      '@media (max-width:30rem){#site-notice-banner{gap:.5rem;padding:.5rem .75rem;' +
      'font-size:12.5px;max-height:min(35vh,8rem)}' +
      '#site-notice-banner button{padding:.4rem .75rem}}';
    document.head.appendChild(style);

    var banner = document.createElement('div');
    banner.id = 'site-notice-banner';
    banner.setAttribute('role', 'region');
    banner.setAttribute('aria-label', 'Site notice about YouTube subscribe prompts');

    var text = document.createElement('p');
    text.textContent = 'This site may ask you to subscribe on YouTube (a reminder popup, or to unlock ' +
      "course content). We only store a session flag, not a tracking cookie, and can't verify if you " +
      'actually subscribed.';

    var button = document.createElement('button');
    button.type = 'button';
    button.textContent = 'Got it';
    button.addEventListener('click', function () {
      try { window.sessionStorage.setItem(ackKey, '1'); } catch (_) { /* storage may be disabled */ }
      document.body.removeAttribute(pendingAttr);
      window.removeEventListener('resize', onResize);
      banner.remove();
      syncBannerHeight(null);
      document.dispatchEvent(new Event('site-notice-acknowledged'));
    });

    banner.append(text, button);
    document.body.append(banner);
    syncBannerHeight(banner);
    var onResize = function () { syncBannerHeight(banner); };
    window.addEventListener('resize', onResize);
  }

  if (!hasAcknowledged()) {
    // Set this as soon as possible (before latest-changes.js, loaded right
    // after this script, checks it) so the subscribe popup waits for the
    // banner to be dismissed first.
    document.body.setAttribute(pendingAttr, '');
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', showBanner);
  else showBanner();
}());
