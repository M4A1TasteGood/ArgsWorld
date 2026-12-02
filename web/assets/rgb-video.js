const toggle = document.getElementById("rgb-video-toggle");
const panel = document.getElementById("rgb-video-panel");
const player = document.getElementById("rgb-video-player");
const errorMessage = document.getElementById("rgb-video-error");
let videoUrl = null;

function loadVideo() {
  if (videoUrl && !player.hasAttribute("src")) {
    player.src = videoUrl;
  }
}

function setOpen(open) {
  panel.hidden = !open;
  toggle.setAttribute("aria-expanded", String(open));
  if (open) {
    loadVideo();
  } else if (player.hasAttribute("src")) {
    player.pause();
  }
}

toggle.addEventListener("click", () => setOpen(panel.hidden));
player.addEventListener("error", () => {
  if (player.error && player.hasAttribute("src")) {
    errorMessage.textContent = "Could not play the generated RGB video.";
    errorMessage.hidden = false;
  }
});

export const rgbVideo = {
  update(url) {
    const nextUrl = typeof url === "string" && url ? url : null;
    if (nextUrl === videoUrl) return;

    if (player.hasAttribute("src")) {
      player.pause();
      player.removeAttribute("src");
      player.load();
    }
    errorMessage.hidden = true;
    videoUrl = nextUrl;
    toggle.hidden = !videoUrl;
    if (!videoUrl) {
      setOpen(false);
    } else if (!panel.hidden) {
      loadVideo();
    }
  },
};
