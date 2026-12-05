// Loads each Altair/Vega-Lite figure from figures/*.json and highlights the current nav link.
(function () {
  "use strict";

  var hosts = Array.prototype.slice.call(document.querySelectorAll(".chart[data-src]"));

  function status(host, text, isError) {
    host.innerHTML = "";
    var p = document.createElement("p");
    p.className = "chart-status" + (isError ? " err" : "");
    p.textContent = text;
    host.appendChild(p);
  }

  function load(host) {
    status(host, "Loading figure…", false);
    host.setAttribute("role", "group");
    host.setAttribute("aria-label", host.getAttribute("data-label") || "Chart");
    return fetch(host.getAttribute("data-src"))
      .then(function (r) {
        if (!r.ok) throw new Error("HTTP " + r.status);
        return r.json();
      })
      .then(function (spec) {
        host.innerHTML = "";
        return vegaEmbed(host, spec, { actions: false, renderer: "canvas" });
      })
      .catch(function (err) {
        status(host, "This figure could not be loaded (" + err.message + "). Reload the page to try again.", true);
      });
  }

  // Load figures one after another so the large map specs do not compete for the main thread.
  if (window.vegaEmbed) {
    hosts.reduce(function (chain, host) {
      return chain.then(function () { return load(host); });
    }, Promise.resolve());
  } else {
    hosts.forEach(function (h) {
      status(h, "The charting library did not load. Check your connection and reload.", true);
    });
  }

  // Mark the nav link for the section in view.
  var links = Array.prototype.slice.call(document.querySelectorAll(".nav a"));
  var sections = links
    .map(function (a) { return document.querySelector(a.getAttribute("href")); })
    .filter(Boolean);

  function markCurrent() {
    var y = window.scrollY + 120;
    var current = sections[0];
    sections.forEach(function (s) { if (s.offsetTop <= y) current = s; });
    links.forEach(function (a) {
      var on = current && a.getAttribute("href") === "#" + current.id;
      if (on) a.setAttribute("aria-current", "true"); else a.removeAttribute("aria-current");
    });
  }
  window.addEventListener("scroll", markCurrent, { passive: true });
  markCurrent();
})();
