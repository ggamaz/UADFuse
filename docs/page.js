"use strict";

const $ = selector => document.querySelector(selector);
const $$ = selector => Array.from(document.querySelectorAll(selector));
const chinese = () => document.documentElement.lang === "zh-CN";
const local = (en, zh) => chinese() ? zh : en;

const menu = $("#menu-toggle");
function showMenu(open) {
  $("nav").classList.toggle("open", open);
  menu.setAttribute("aria-expanded", String(open));
}
menu.onclick = () => showMenu(menu.getAttribute("aria-expanded") !== "true");
document.addEventListener("click", event => {
  if (!menu.contains(event.target)) showMenu(false);
});
const chapters = $$("nav a");
function markChapter() {
  let active = chapters[0];
  for (const a of chapters) {
    if ($(a.hash).getBoundingClientRect().top <= 124) active = a;
  }
  if (scrollY + innerHeight >= document.documentElement.scrollHeight - 3) active = chapters.at(-1);
  for (const a of chapters) {
    if (a === active) a.setAttribute("aria-current", "location");
    else a.removeAttribute("aria-current");
  }
}
window.addEventListener("scroll", markChapter, { passive: true });
window.addEventListener("resize", markChapter);

// The three files for each scene share the same coordinates and aspect ratio.
const scenes = [
  ["stripe", "DeMMI-RF", "IR stripes", "红外条纹",
    "The fused image suppresses vertical stripes while retaining both pedestrians at the crossing.",
    "融合图抑制了车身上的竖向条纹，同时保留了路口两位行人的轮廓。"],
  ["noise25", "DeMMI-RF", "Noise σ25", "噪声 σ25",
    "Two people behind the parked cars are easier to see in the infrared and fused images.",
    "在红外图和融合图中，停放车辆后面的两个人更清晰。"],
  ["blur", "DeMMI-RF", "Defocus", "失焦模糊",
    "Compare the outline of the rider and the front of the car against the blurred headlights.",
    "对比模糊车灯附近的骑车人轮廓和汽车前部。"],
  ["haze", "DeMMI-RF", "Haze", "雾霾",
    "Follow the curb and the cyclist through the haze beside the parked trucks.",
    "观察雾中路缘的线条以及停放车辆旁的骑车人。"],
  ["noise15", "DeMMI-RF", "Noise σ15", "噪声 σ15",
    "Inspect the riders in the sunlit street and the edges of the parked cars.",
    "观察阳光下街道上的骑车人和停放车辆的边缘。"],
  ["noise50", "DeMMI-RF", "Noise σ50", "噪声 σ50",
    "Compare the heavily corrupted road surface with the outlines of the vehicles.",
    "观察严重噪声干扰下的路面和车辆轮廓。"],
  ["dvtod", "DVTOD", "Compound", "复合退化",
    "Haze, defocus blur, visible noise and infrared stripes occur together. Look for the lone pedestrian.",
    "雾霾、失焦、可见光噪声和红外条纹同时出现，留意路边的行人。"],
  ["m3svd", "M3SVD", "Clean", "无退化",
    "This pair has no added degradation. Inspect the people in front of the building.",
    "这对图像未添加退化。观察建筑物前的人群。"],
  ["visdrone", "VisDrone", "Real haze", "真实雾霾",
    "Compare the rooftops under real haze. No clean visible reference is available for this scene.",
    "对比真实雾霾下的屋顶轮廓。该场景没有无雾可见光参考图。"]
];
const frames = $$(".frame");
const images = $$(".frame img");
const triptych = $(".triptych");
let sceneIndex = 0;
let changeId = 0;
let pinned = false;

function selectButton(buttons, index) {
  buttons.forEach((button, i) => button.setAttribute("aria-pressed", String(i === index)));
}

function renderSceneText() {
  const [key, dataset, name, zh, caption, zhCaption] = scenes[sceneIndex];
  comparison.dataset.scene = key;
  const title = dataset + " · " + local(name, zh).replace("σ", "σ = ");
  $("#scene-label").textContent = title;
  $("#inspector-title").textContent = title;
  $("#observation").textContent = local(caption, zhCaption);
  $$(".scenes button").forEach((button, i) => {
    button.lastElementChild.textContent = local(scenes[i][2], scenes[i][3]);
    button.title = scenes[i][1] + " · " + button.textContent;
  });
  frames.forEach((frame, i) => {
    images[i].alt = title + " · " + frame.querySelector(".tag").textContent;
    frame.setAttribute("aria-label", local("Pin linked zoom on ", "固定联动放大区域，") + images[i].alt);
  });
  selectButton($$(".scenes button"), sceneIndex);
  $("#current-scene").textContent = [sceneIndex + 1, scenes.length].map(n => String(n).padStart(2, "0")).join(" / ");
  updateComparison();
  updateHint();
}

async function changeScene(index) {
  const id = ++changeId;
  const [key] = scenes[index];
  const next = ["vi.jpg", "ir.jpg", "fused.png"].map(suffix => {
    const img = new Image();
    img.src = `assets/scenes/${key}-${suffix}`;
    return img;
  });
  viewer.setAttribute("aria-busy", "true");
  $("#scene-label").textContent = local("Loading ", "载入中 ") + scenes[index][1] + "…";
  try {
    // Change all panels together, even on a slow connection.
    await Promise.all(next.map(img => img.decode()));
    if (id !== changeId) return;
    clearLens();
    sceneIndex = index;
    images.forEach((img, i) => { img.src = next[i].src; });
    renderSceneText();
    if (!inspector.open) revealThumbnail();
  } catch {
    if (id === changeId) $("#scene-label").textContent = local("Could not load scene. Try again.", "场景载入失败，请重试。");
  } finally {
    if (id === changeId) viewer.removeAttribute("aria-busy");
  }
}
scenes.forEach(([key], i) => {
  const button = document.createElement("button");
  const img = new Image();
  img.src = `assets/thumbs/${key}.webp`;
  img.alt = "";
  button.append(img, document.createElement("span"));
  button.onclick = () => changeScene(i);
  $(".scenes").append(button);
});

function updateHint() {
  if (triptych.hidden) {
    $("#hint use").setAttribute("href", "#drag");
    $("#hint span").textContent = local("Drag the divider to compare", "拖动分界线对比输入与融合结果");
    return;
  }
  $("#hint use").setAttribute("href", "#zoom");
  const touch = matchMedia("(hover: none)").matches;
  $("#hint span").textContent = pinned
    ? local("Select again to unpin", "再次点击取消固定")
    : touch ? local("Tap a point to magnify all three views", "轻触任意位置，同步放大三张图")
      : local("Hover to magnify · Click to pin", "移入可同步放大，点击固定位置");
}

function clearLens() {
  pinned = false;
  triptych.classList.remove("magnifying", "pinned");
  frames.forEach(frame => frame.setAttribute("aria-pressed", "false"));
  updateHint();
}

let position = [0.5, 0.5];
const clamp = (n, min, max) => Math.min(max, Math.max(min, n));
function showLens(x, y) {
  position = [clamp(x, 0, 1), clamp(y, 0, 1)];
  triptych.classList.add("magnifying");
  frames.forEach((frame, i) => {
    const lens = frame.querySelector(".lens");
    const width = frame.clientWidth;
    const height = frame.clientHeight;
    const size = lens.offsetWidth;
    const scale = 3;
    const left = clamp(position[0] * width - size / 2, 0, width - size);
    const top = clamp(position[1] * height - size / 2, 0, height - size);
    const x0 = lens.clientWidth / 2 - position[0] * width * scale;
    const y0 = lens.clientHeight / 2 - position[1] * height * scale;
    lens.style.left = left + "px";
    lens.style.top = top + "px";
    lens.style.backgroundImage = `url("${images[i].src}")`;
    lens.style.backgroundSize = `${width * scale}px ${height * scale}px`;
    lens.style.backgroundPosition = `${clamp(x0, lens.clientWidth - width * scale, 0)}px ${clamp(y0, lens.clientHeight - height * scale, 0)}px`;
  });
}
function inspect(event) {
  const box = event.currentTarget.getBoundingClientRect();
  showLens((event.clientX - box.left) / box.width, (event.clientY - box.top) / box.height);
}
frames.forEach(frame => {
  frame.onpointermove = event => {
    if (!pinned && event.pointerType !== "touch") inspect(event);
  };
  frame.onpointerleave = () => { if (!pinned) clearLens(); };
  frame.onclick = event => {
    if (pinned) return clearLens();
    if (event.detail === 0) showLens(0.5, 0.5);
    else inspect(event);
    pinned = true;
    triptych.classList.add("pinned");
    frames.forEach(item => item.setAttribute("aria-pressed", "true"));
    updateHint();
  };
  frame.onkeydown = event => {
    const delta = {ArrowUp: [0, -1], ArrowDown: [0, 1], ArrowLeft: [-1, 0], ArrowRight: [1, 0]}[event.key];
    if (pinned && delta) {
      event.preventDefault();
      showLens(position[0] + delta[0] * .04, position[1] + delta[1] * .04);
    }
  };
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape") { clearLens(); showMenu(false); }
});
window.addEventListener("resize", () => { if (pinned) showLens(...position); });

// The large preview and its full-frame dialog share one set of images and controls.
const viewer = $("#viewer");
const inspector = $("#inspector");
const comparison = $("#comparison");
const range = $(".split-view input");
const inputs = $$(".sources button");
const modes = $$(".modes button");
let selectedChannel = null;

function updateComparison() {
  // Start with the degraded input until the viewer explicitly chooses a channel.
  const channel = selectedChannel ?? (comparison.dataset.scene === "stripe" ? 1 : 0);
  const button = inputs.find(item => Number(item.dataset.channel) === channel);
  for (const input of inputs) input.setAttribute("aria-pressed", String(input === button));
  $(".source").src = images[channel].src;
  $(".source").alt = images[channel].alt;
  $(".fused").src = images[2].src;
  $(".fused").alt = images[2].alt;
  range.setAttribute("aria-label", button.textContent + local(" image width (%)", "图像宽度（%）"));
}
inputs.forEach(button => {
  button.onclick = () => {
    selectedChannel = Number(button.dataset.channel);
    updateComparison();
  };
});
range.oninput = () => comparison.style.setProperty("--split", range.value + "%");
modes.forEach((button, index) => {
  button.onclick = () => {
    clearLens();
    comparison.hidden = index === 1;
    triptych.hidden = index === 0;
    selectButton(modes, index);
    updateHint();
  };
});

function moveScene(direction) {
  const index = (sceneIndex + direction + scenes.length) % scenes.length;
  changeScene(index);
}
$("#next").onclick = () => moveScene(1);
$("#previous").onclick = () => moveScene(-1);
$("#expand-view").onclick = () => {
  clearLens();
  inspector.append(viewer);
  inspector.showModal();
  if (!comparison.hidden) range.focus();
};
inspector.onclose = () => {
  clearLens();
  $(".scenes").before(viewer);
  revealThumbnail();
  $("#expand-view").focus({preventScroll: true});
};

function revealThumbnail() {
  const strip = $(".scenes");
  const button = strip.children[sceneIndex];
  const bounds = strip.getBoundingClientRect();
  const thumb = button.getBoundingClientRect();
  if (thumb.left < bounds.left || thumb.right > bounds.right) {
    strip.scrollLeft += thumb.left - bounds.left + (thumb.width - bounds.width) / 2;
  }
}

const labels = {
  "#expand-view": ["Full image", "查看完整图像"],
  "#previous": ["Previous scene", "上一组"],
  "#next": ["Next scene", "下一组"],
  ".sources": ["Input", "输入模态"],
  ".modes": ["Comparison mode", "对比方式"],
  ".scenes": ["Scene", "场景"],
  "#chapters": ["Sections", "页面导航"],
};

const lightbox = $("#lightbox");
const scrollImage = $(".scroll-image");
const largeImage = $(".scroll-image img");
function zoomFigure(actual, x = .5, y = .5) {
  scrollImage.classList.toggle("actual", actual);
  $(".zoom-toggle").setAttribute("aria-pressed", String(actual));
  $(".zoom-toggle span").textContent = actual ? local("Fit", "适应窗口") : "100%";
  scrollImage.scrollLeft = largeImage.clientWidth * x - scrollImage.clientWidth / 2;
  scrollImage.scrollTop = largeImage.clientHeight * y - scrollImage.clientHeight / 2;
}
$$(".enlarge").forEach(link => {
  link.onclick = event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey) return;
    event.preventDefault();
    largeImage.src = link.href;
    largeImage.alt = link.querySelector("img").alt;
    lightbox.showModal();
    zoomFigure(false);
  };
});
$(".zoom-toggle").onclick = () => zoomFigure(!scrollImage.classList.contains("actual"));
largeImage.onclick = event => {
  zoomFigure(!scrollImage.classList.contains("actual"), event.offsetX / largeImage.clientWidth, event.offsetY / largeImage.clientHeight);
};
$$("dialog").forEach(dialog => {
  dialog.querySelector(".dismiss").onclick = () => dialog.close();
  dialog.onclick = event => {
    if (event.target !== dialog) return;
    const rect = dialog.getBoundingClientRect();
    if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) dialog.close();
  };
});

const notes = {
  "DeMMI-RF": ["Single degradations include visible noise, defocus blur, haze and infrared stripes.", "单一退化包括可见光噪声、失焦模糊、雾霾和红外条纹。"],
  "EMS": ["On EMS, the student leads in QNCIE, artifact suppression and SSIM. The teacher scores highest on MUSIQ.", "学生模型在 EMS 上的 QNCIE、伪影抑制和 SSIM 最优，教师模型的 MUSIQ 最高。"],
  "DVTOD": ["DVTOD combines haze, defocus blur, noise (σ = 50) and infrared stripes in the same pair.", "DVTOD 在同一对图像上叠加雾霾、失焦、噪声（σ = 50）和红外条纹。"],
  "M3SVD": ["Clean image pairs test whether fusion preserves structure when no degradation is added.", "使用未添加退化的图像对，考察融合时能否保留原始结构。"]
};
const datasets = $$(".datasets button");
let datasetIndex = 0;
function renderTable(index) {
  datasetIndex = index;
  selectButton(datasets, index);
  const dataset = datasets[index].textContent;
  $("#dataset-note").textContent = local(...notes[dataset]);
  $("table caption").textContent = dataset + local(" fusion results", " 融合结果");
  const rows = Object.entries(benchmarks[dataset]);
  const ranks = rows[0][1].map((_, i) =>
    rows.map(([, values]) => values[i]).sort((a, b) => i === 2 ? a - b : b - a)
  );
  const tbody = $("tbody");
  tbody.replaceChildren();
  rows.forEach(([method, values]) => {
    const row = tbody.insertRow();
    const label = document.createElement("th");
    label.scope = "row";
    label.textContent = method === "Teacher" ? local("Teacher", "教师模型") : method;
    row.append(label);
    values.forEach((v, i) => {
      const cell = row.insertCell();
      const rank = ranks[i].indexOf(v);
      const content = document.createElement(rank === 0 ? "strong" : rank === 1 ? "u" : "span");
      content.textContent = v.toFixed(4);
      cell.append(content);
    });
  });
}
datasets.forEach((button, i) => { button.onclick = () => renderTable(i); });

const copy = $("#copy-citation");
let resetText;
function resetCopy() {
  copy.querySelector("span").textContent = local("Copy BibTeX", "复制 BibTeX");
}
copy.onclick = async () => {
  const block = $("pre code");
  try {
    await navigator.clipboard.writeText(block.textContent);
    copy.querySelector("span").textContent = local("Copied", "已复制");
  } catch {
    const selection = getSelection();
    selection.selectAllChildren(block);
    copy.querySelector("span").textContent = local("Selected · Copy manually", "已选中，请手动复制");
  }
  clearTimeout(resetText);
  resetText = setTimeout(resetCopy, 2400);
};

const translated = $$("[data-zh]").map(el => [el, el.textContent]);
function changeLanguage(zh) {
  document.documentElement.lang = zh ? "zh-CN" : "en";
  for (const [el, original] of translated) el.textContent = local(original, el.dataset.zh);
  const toggle = $("#lang span");
  toggle.textContent = local("中文", "English");
  toggle.lang = local("zh-CN", "en");
  for (const [selector, names] of Object.entries(labels)) {
    $(selector).setAttribute("aria-label", local(...names));
  }
  $("#expand-view").title = local(...labels["#expand-view"]);
  $$(".dismiss").forEach(el => el.setAttribute("aria-label", local("Close", "关闭")));
  menu.setAttribute("aria-label", local("Menu", "菜单"));
  renderSceneText();
  renderTable(datasetIndex);
  resetCopy();
  markChapter();
}
$("#lang").onclick = () => {
  changeLanguage(!chinese());
  try { localStorage.setItem("uadfuse-lang", document.documentElement.lang); } catch { /* Storage is optional. */ }
};
let initialZh = false;
try { initialZh = localStorage.getItem("uadfuse-lang") === "zh-CN"; } catch { /* Use English. */ }
changeLanguage(initialZh);
