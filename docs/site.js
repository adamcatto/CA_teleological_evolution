// The start page. The drawing itself is in grid.js.
trial($('#loop'));
painterButtons($('#watchpaint'));
player($('#watchpaint'), true); player($('#watch'), false); player($('#watchnet'), true);
gallery($('#gallery'));
learningCurve($('#learncurve'));
learningStages($('#stages'));
for (const name of ['strict', 'relaxed']) perceptronStages($(`#${name}`), name);
painterStages($('#paintstages'));
painterWay($('#way'));
