(function () {
  "use strict";

  function setActive(buttons, activeButton) {
    buttons.forEach(function (button) {
      var active = button === activeButton;
      button.classList.toggle("active", active);
      if (button.hasAttribute("aria-selected")) {
        button.setAttribute("aria-selected", active ? "true" : "false");
      }
    });
  }

  var benchmarkButtons = Array.prototype.slice.call(document.querySelectorAll("[data-tab]"));
  var benchmarkPanels = Array.prototype.slice.call(document.querySelectorAll(".tab-panel"));
  benchmarkButtons.forEach(function (button) {
    button.addEventListener("click", function () {
      var target = button.getAttribute("data-tab");
      setActive(benchmarkButtons, button);
      benchmarkPanels.forEach(function (panel) {
        panel.classList.toggle("active", panel.id === target);
        panel.hidden = panel.id !== target;
      });
    });
  });

  var cliButtons = Array.prototype.slice.call(document.querySelectorAll("[data-cli]"));
  var cliPanels = {
    setup: document.getElementById("cli-setup"),
    dataset: document.getElementById("cli-dataset"),
    train: document.getElementById("cli-train")
  };
  cliButtons.forEach(function (button) {
    button.addEventListener("click", function () {
      var target = button.getAttribute("data-cli");
      setActive(cliButtons, button);
      Object.keys(cliPanels).forEach(function (key) {
        if (cliPanels[key]) {
          cliPanels[key].classList.toggle("active", key === target);
          cliPanels[key].hidden = key !== target;
        }
      });
    });
  });

  var lightbox = document.getElementById("lightbox");
  var lightboxImage = document.getElementById("lightbox-image");
  var lightboxCaption = document.getElementById("lightbox-caption");
  var closeButton = document.querySelector(".lightbox-close");

  var lightboxOpener = null;

  function closeLightbox() {
    if (!lightbox || !lightbox.classList.contains("open")) return;
    lightbox.classList.remove("open");
    lightbox.setAttribute("aria-hidden", "true");
    lightboxImage.removeAttribute("src");
    document.body.classList.remove("lightbox-open");
    if (lightboxOpener) lightboxOpener.focus({ preventScroll: true });
  }

  document.querySelectorAll("[data-lightbox-src]").forEach(function (trigger) {
    trigger.addEventListener("click", function () {
      lightboxOpener = trigger;
      lightboxImage.src = trigger.getAttribute("data-lightbox-src");
      lightboxImage.alt = trigger.querySelector("img") ? trigger.querySelector("img").alt : "Enlarged paper figure";
      lightboxCaption.textContent = trigger.getAttribute("data-lightbox-caption") || "";
      lightbox.classList.add("open");
      lightbox.setAttribute("aria-hidden", "false");
      document.body.classList.add("lightbox-open");
      closeButton.focus();
    });
  });
  if (closeButton) closeButton.addEventListener("click", closeLightbox);
  if (lightbox) {
    lightbox.addEventListener("click", function (event) {
      if (event.target === lightbox) closeLightbox();
    });
  }
  document.addEventListener("keydown", function (event) {
    if (event.key === "Escape") closeLightbox();
    if (event.key === "Tab" && lightbox && lightbox.classList.contains("open")) {
      event.preventDefault();
      closeButton.focus();
    }
  });

  function fallbackCopy(text) {
    var area = document.createElement("textarea");
    area.value = text;
    area.setAttribute("readonly", "");
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.focus();
    area.select();
    var copied = false;
    try { copied = document.execCommand("copy"); } catch (error) { copied = false; }
    document.body.removeChild(area);
    return copied;
  }

  function showCopyState(button, copied) {
    var original = button.getAttribute("data-copy-label") || "Copy";
    button.textContent = copied ? "Copied" : "Copy failed";
    button.classList.toggle("copied", copied);
    window.setTimeout(function () {
      button.textContent = original;
      button.classList.remove("copied");
    }, 1800);
  }

  document.querySelectorAll("[data-copy-target]").forEach(function (button) {
    button.setAttribute("data-copy-label", button.textContent);
    button.addEventListener("click", function () {
      var target = document.getElementById(button.getAttribute("data-copy-target"));
      if (!target) { showCopyState(button, false); return; }
      var text = target.innerText || target.textContent || "";
      if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
        navigator.clipboard.writeText(text).then(function () {
          showCopyState(button, true);
        }).catch(function () {
          showCopyState(button, fallbackCopy(text));
        });
      } else {
        showCopyState(button, fallbackCopy(text));
      }
    });
  });

  // Table 2 is the single source for every comparison bar and filter.
  var tableRows = Array.from(document.querySelectorAll("#table2 tbody tr"));
  var currentDataset = "";
  var currentSetting = "without";
  var benchmarkData = [];
  tableRows.forEach(function (row) {
    if (row.classList.contains("group")) {
      currentDataset = row.textContent.split(" · ")[0].trim();
      currentSetting = row.textContent.includes("Without") ? "without" : "with";
    } else {
      var cells = row.querySelectorAll("td");
      benchmarkData.push({ dataset: currentDataset, setting: currentSetting,
        method: cells[1].textContent.trim(), r1: cells[14].textContent.trim(),
        map: cells[16].textContent.trim() });
    }
    row.dataset.benchmark = currentDataset;
  });

  var chartDataset = "CUHK-PEDES(M)";
  var chartPretraining = document.getElementById("chart-pretraining");
  var chartMethods = ["CCLM", "X²-VLM", "CCRK", "Bi-IRRA", "ViSeLA"];
  function renderBars() {
    var setting = chartPretraining.value;
    var selected = benchmarkData.filter(function (r) {
      return r.dataset === chartDataset && r.setting === setting;
    });
    ["r1", "map"].forEach(function (metric) {
      var host = document.getElementById(metric === "r1" ? "chart-r1" : "chart-map");
      host.replaceChildren();
      chartMethods.forEach(function (method) {
        var result = selected.find(function (r) { return r.method === method; });
        if (!result) return;
        var row = document.createElement("div");
        row.className = "bar-row" + (method === "ViSeLA" ? " ours" : "");
        row.dataset.method = method;
        var label = document.createElement("span");
        label.textContent = method;
        var track = document.createElement("span");
        track.className = "bar-track";
        track.setAttribute("aria-hidden", "true");
        var bar = document.createElement("span");
        bar.className = "bar-fill";
        bar.style.width = result[metric] + "%";
        track.appendChild(bar);
        var value = document.createElement("strong");
        value.textContent = result[metric];
        row.append(label, track, value);
        host.appendChild(row);
      });
    });
    document.getElementById("chart-note").textContent = chartDataset + " · " +
      (setting === "without" ? "Without large-scale person-centric pretraining; all five methods are reported." :
      "With large-scale person-centric pretraining; Table 2 reports Bi-IRRA and ViSeLA in this setting. CCLM, X²-VLM and CCRK have no reported rows here.");
  }
  var datasetButtons = Array.from(document.querySelectorAll("[data-dataset]"));
  var tableFilter = document.getElementById("table-dataset-filter");
  function filterTable(dataset) {
    tableRows.forEach(function (row) {
      row.hidden = dataset !== "all" && row.dataset.benchmark !== dataset;
    });
  }
  datasetButtons.forEach(function (button) {
    button.addEventListener("click", function () {
      chartDataset = button.dataset.dataset;
      datasetButtons.forEach(function (b) {
        b.classList.toggle("active", b === button);
        b.setAttribute("aria-pressed", String(b === button));
      });
      tableFilter.value = chartDataset;
      filterTable(chartDataset);
      renderBars();
    });
  });
  tableFilter.addEventListener("change", function () {
    filterTable(tableFilter.value);
    if (tableFilter.value !== "all") {
      chartDataset = tableFilter.value;
      datasetButtons.forEach(function (b) {
        b.classList.toggle("active", b.dataset.dataset === chartDataset);
        b.setAttribute("aria-pressed", String(b.dataset.dataset === chartDataset));
      });
      renderBars();
    }
  });
  chartPretraining.addEventListener("change", renderBars);
  renderBars();

  var sampleButtons = Array.from(document.querySelectorAll("[data-sample]"));
  var samplePanels = Array.from(document.querySelectorAll(".sample-panel"));
  sampleButtons.forEach(function (button) {
    button.addEventListener("click", function () {
      setActive(sampleButtons, button);
      samplePanels.forEach(function (panel) {
        panel.hidden = panel.id !== button.getAttribute("aria-controls");
        panel.classList.toggle("active", !panel.hidden);
      });
    });
  });
  document.getElementById("highlight-attributes").addEventListener("change", function (event) {
    document.getElementById("showcase").classList.toggle("highlights-off", !event.target.checked);
  });

  // Roving focus supports keyboard navigation through all tab groups.
  document.querySelectorAll('[role="tablist"]').forEach(function (list) {
    var tabs = Array.from(list.querySelectorAll('[role="tab"]'));
    tabs.forEach(function (tab, index) {
      var targetId = tab.dataset.tab || (tab.dataset.cli ? "cli-" + tab.dataset.cli : tab.getAttribute("aria-controls"));
      tab.id = tab.id || "tab-" + targetId;
      tab.setAttribute("aria-controls", targetId);
      var panel = document.getElementById(targetId);
      panel.setAttribute("role", "tabpanel");
      panel.setAttribute("aria-labelledby", tab.id);
      panel.tabIndex = 0;
      panel.hidden = tab.getAttribute("aria-selected") !== "true";
      tab.tabIndex = panel.hidden ? -1 : 0;
      tab.addEventListener("click", function () {
        tabs.forEach(function (t) { t.tabIndex = t === tab ? 0 : -1; });
      });
      tab.addEventListener("keydown", function (event) {
        var next;
        if (event.key === "ArrowRight") next = (index + 1) % tabs.length;
        if (event.key === "ArrowLeft") next = (index + tabs.length - 1) % tabs.length;
        if (event.key === "Home") next = 0;
        if (event.key === "End") next = tabs.length - 1;
        if (next !== undefined) {
          event.preventDefault();
          tabs[next].focus();
          tabs[next].click();
        }
      });
    });
  });
}());
