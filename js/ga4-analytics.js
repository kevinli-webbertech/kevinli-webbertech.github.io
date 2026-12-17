// Google Analytics 4 (GA4) tracking snippet, shared across the whole site.
//
// This is the reusable single source of truth for the site's Measurement
// ID. Every page loads this one file via <script src="/js/ga4-analytics.js"
// defer></script> instead of repeating Google's inline gtag.js snippet, so
// the Measurement ID only needs to be updated in one place if it ever
// changes. See AGENTS.md for the convention new pages must follow.
//
// This uses Google's current "Install manually" snippet for this property
// (the gtm.js loader with the Measurement ID embedded in the URL), which
// does not need a separate gtag('config', ...) call — the ID in the script
// URL is enough to activate tracking.
(function () {
  'use strict';
  var MEASUREMENT_ID = 'G-777LFSMTYR';

  var gaScript = document.createElement('script');
  gaScript.async = true;
  gaScript.src = 'https://www.googletagmanager.com/gtm.js?id=' + MEASUREMENT_ID;
  document.head.appendChild(gaScript);

  window.dataLayer = window.dataLayer || [];
  function gtag() { window.dataLayer.push(arguments); }
  window.gtag = gtag;
  gtag('js', new Date());
}());
