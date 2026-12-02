(() => {
  const $ = (id) => document.getElementById(id);

  const els = {
    file: $("file"), drop: $("drop"), stage: $("stage"), base: $("base"),
    toolbar: $("toolbar"), reset: $("reset"),
    empty: $("empty"), loading: $("loading"), error: $("error"), errorMsg: $("errorMsg"),
    result: $("result"), verdict: $("verdict"), verdictSub: $("verdictSub"),
    tumorVal: $("tumorVal"), tumorThr: $("tumorThr"), tumorBar: $("tumorBar"),
    malBlock: $("malBlock"), malVal: $("malVal"), malThr: $("malThr"), malBar: $("malBar"),
    areaUnet: $("areaUnet"), areaRl: $("areaRl"), rlSteps: $("rlSteps"), time: $("time"),
    normalNote: $("normalNote"),
  };

  const LABELS = {
    normal: { title: "Normal", sub: "Aucune lésion détectée." },
    benign: { title: "Lésion bénigne", sub: "Une lésion est détectée, classée comme probablement bénigne." },
    malignant: { title: "Lésion suspecte", sub: "Une lésion est détectée, classée comme suspecte de malignité." },
  };

  let objectUrl = null;

  const pct = (v, digits = 1) => `${(v * 100).toFixed(digits)} %`;

  function show(which) {
    for (const key of ["empty", "loading", "error", "result"]) {
      els[key].hidden = key !== which;
    }
  }

  function setBar(bar, score, threshold) {
    bar.querySelector(".fill").style.width = `${Math.min(100, Math.max(0, score * 100))}%`;
    bar.querySelector(".tick").style.left = `${Math.min(100, Math.max(0, threshold * 100))}%`;
  }

  function render(r) {
    const info = LABELS[r.label];
    els.verdict.textContent = info.title;
    els.verdict.className = `verdict ${r.label}`;
    els.verdictSub.textContent = info.sub;

    els.tumorVal.textContent = pct(r.p_tumor);
    els.tumorThr.textContent = pct(r.thresholds.tumor);
    setBar(els.tumorBar, r.p_tumor, r.thresholds.tumor);

    els.malBlock.hidden = !r.tumor_detected;
    els.malVal.textContent = pct(r.p_malignant_if_tumor);
    els.malThr.textContent = pct(r.thresholds.malignant);
    setBar(els.malBar, r.p_malignant_if_tumor, r.thresholds.malignant);

    els.areaUnet.textContent = `${r.lesion_area_pct.unet.toFixed(2)} % de l'image`;
    els.areaRl.textContent = `${r.lesion_area_pct.rl.toFixed(2)} % de l'image`;
    els.rlSteps.textContent = String(r.rl_steps);
    els.time.textContent = `${(r.inference_ms / 1000).toFixed(1)} s`;
    els.normalNote.hidden = r.tumor_detected;

    show("result");
  }

  async function analyze(file) {
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = URL.createObjectURL(file);
    els.base.src = objectUrl;
    els.stage.hidden = false;
    els.toolbar.hidden = false;
    show("loading");

    const form = new FormData();
    form.append("image", file);

    try {
      const response = await fetch("/api/predict", { method: "POST", body: form });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.error || `Erreur ${response.status}`);
      render(data);
    } catch (err) {
      els.errorMsg.textContent = err.message || "Erreur réseau : le serveur ne répond pas.";
      show("error");
    }
  }

  function reset() {
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = null;
    els.file.value = "";
    els.base.removeAttribute("src");
    els.stage.hidden = true;
    els.toolbar.hidden = true;
    show("empty");
  }

  els.file.addEventListener("change", () => {
    if (els.file.files.length) analyze(els.file.files[0]);
  });

  ["dragenter", "dragover"].forEach((type) =>
    els.drop.addEventListener(type, (e) => { e.preventDefault(); els.drop.classList.add("is-over"); })
  );
  ["dragleave", "drop"].forEach((type) =>
    els.drop.addEventListener(type, (e) => { e.preventDefault(); els.drop.classList.remove("is-over"); })
  );
  els.drop.addEventListener("drop", (e) => {
    const file = e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) analyze(file);
  });

  els.reset.addEventListener("click", reset);

  show("empty");
})();
