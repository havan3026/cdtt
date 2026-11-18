(function () {
  var href = "/favicon?v=20261111";
  var links = document.querySelectorAll("link[rel~='icon']");
  if (!links.length) {
    var l = document.createElement("link"); l.rel = "icon"; document.head.appendChild(l); links = [l];
  }
  links.forEach(function (l) { l.href = href; });
})();