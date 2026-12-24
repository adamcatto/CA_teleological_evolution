// The videos of initial grids across trials: one player, one button for each method
{
  const video = document.getElementById('plasticvideo'), text = document.getElementById('plastictext');
  const buttons = document.querySelectorAll('[data-video]');
  buttons.forEach(b => b.addEventListener('click', () => {
    buttons.forEach(o => o.setAttribute('aria-pressed', o === b));
    video.poster = `plasticity/${b.dataset.video}.jpg`;
    video.src = `plasticity/${b.dataset.video}.mp4`;
    text.textContent = b.dataset.text;
    video.play().catch(() => {});
  }));
}
