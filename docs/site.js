"use strict";
document.querySelectorAll("[data-copy]").forEach((button) => {
  button.addEventListener("click", async () => {
    const text = document.getElementById(button.dataset.copy).textContent;
    try {
      await navigator.clipboard.writeText(text);
      button.textContent = "Copied";
      document.getElementById("copy-status").textContent = "Commands copied.";
    } catch (_) {
      button.textContent = "Select text";
      const range = document.createRange();
      range.selectNodeContents(document.getElementById(button.dataset.copy));
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      document.getElementById("copy-status").textContent = "Commands selected. Use your keyboard to copy.";
    }
    setTimeout(() => { button.textContent = "Copy"; }, 2500);
  });
});
