// 4-slide update for the head: forecasting data-centre temperature a day ahead.  Numbers come from m100_next/fliess_exp result files.
const pptxgen = require('pptxgenjs');
const React = require('react');
const RDS = require('react-dom/server');
const sharp = require('sharp');
const { FaDatabase, FaChartLine, FaSnowflake } = require('react-icons/fa');
const SKILL = 'C:/Users/localadmin/.claude/skills/synced/bd19f827-c26d-495b-8c07-63395cff6180_d61acfea-1988-4a18-940b-9cf98558644b/pptx';
const { applyTheme } = require(SKILL + '/scripts/apply_theme.js');
const OUT = 'C:/Projects/ayush.s/Thermal_Forecasting_Update_6slides_Ayush.pptx';

const THEME = {
  name: 'Thermal Teal', headFontFace: 'Calibri', bodyFontFace: 'Calibri',
  colors: { dk1: '1B2A30', lt1: 'FFFFFF', dk2: '0B3C49', lt2: 'EEF3F4', accent1: 'F28C28', accent2: '12707F', accent3: '6FA8B3',
            accent4: '8A9AA0', accent5: 'C9D6D9', accent6: 'B5472E', hlink: '12707F', folHlink: '8A9AA0' },
};
const HEX = { dark: '0B3C49', teal: '12707F', soft: '6FA8B3', orange: 'F28C28', grey: '8A9AA0', ink: '1B2A30', line: 'C9D6D9', pale: 'EEF3F4' };

async function icon(Icon, color) {
  const svg = RDS.renderToStaticMarkup(React.createElement(Icon, { color: '#' + color, size: 256 }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return 'image/png;base64,' + buf.toString('base64');
}

(async () => {
  const pres = new pptxgen();
  pres.layout = 'LAYOUT_16x9';                       // 10 x 5.625 in
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  pres.title = 'Forecasting data-centre temperature a day ahead';
  pres.author = 'Ayush Shukla';
  const C = pres.SchemeColor;

  const footer = (color) => ({ text: { text: 'Thermal Sensing and Intelligence  ·  Data Science', options: { x: 0.6, y: 5.2, w: 6, h: 0.3, fontSize: 10, color, margin: 0 } } });
  pres.defineSlideMaster({
    title: 'LIGHT', background: { color: C.background1 },
    slideNumber: { x: 9.0, y: 5.2, w: 0.4, h: 0.3, fontSize: 10, color: HEX.grey, align: 'right' },
    objects: [footer(HEX.grey),
      { placeholder: { options: { name: 'title', type: 'title', x: 0.6, y: 0.62, w: 8.8, h: 0.7, fontFace: 'Calibri', fontSize: 32, bold: true, color: C.text1, valign: 'top', align: 'left', margin: 0 }, text: '' } }],
  });
  pres.defineSlideMaster({
    title: 'DARK', background: { color: C.text2 },
    slideNumber: { x: 9.0, y: 5.2, w: 0.4, h: 0.3, fontSize: 10, color: HEX.soft, align: 'right' },
    objects: [footer(HEX.soft),
      { placeholder: { options: { name: 'title', type: 'title', x: 0.6, y: 0.62, w: 8.8, h: 0.7, fontFace: 'Calibri', fontSize: 32, bold: true, color: C.background1, valign: 'top', align: 'left', margin: 0 }, text: '' } }],
  });
  pres.defineSlideMaster({
    title: 'COVER', background: { color: C.text2 },
    slideNumber: { x: 9.0, y: 5.2, w: 0.4, h: 0.3, fontSize: 10, color: HEX.soft, align: 'right' },
    objects: [footer(HEX.soft),
      { placeholder: { options: { name: 'title', type: 'title', x: 0.6, y: 1.2, w: 4.7, h: 1.3, fontFace: 'Calibri', fontSize: 40, bold: true, color: C.background1, valign: 'top', align: 'left', margin: 0 }, text: '' } }],
  });
  const label = (s, txt, color) => s.addText(txt, { x: 0.6, y: 0.3, w: 8.8, h: 0.28, fontSize: 12, bold: true, color, charSpacing: 3, margin: 0, isTextBox: true, objectName: 'Section label' });

  // ------------------------------------------------------------------ 1. title: the goal
  pres.addSection({ title: 'Goal' });
  let s = pres.addSlide({ masterName: 'COVER', sectionTitle: 'Goal' });
  label(s, 'THERMAL SENSING AND INTELLIGENCE', C.accent1);
  s.addText('Plan cooling a day ahead', { placeholder: 'title' });
  s.addText('Forecasting data-centre temperature for the next 24 hours, every 15 minutes, every night at midnight', { x: 0.6, y: 2.65, w: 4.5, h: 1.0, fontSize: 16, color: C.accent5, margin: 0, isTextBox: true });
  s.addText('Ayush Shukla  ·  Manepalli Ratna Sri', { x: 0.6, y: 4.2, w: 4.5, h: 0.3, fontSize: 14, bold: true, color: C.background1, margin: 0, isTextBox: true });
  s.addText('December 2026', { x: 0.6, y: 4.5, w: 4.5, h: 0.3, fontSize: 12, color: C.accent3, margin: 0, isTextBox: true });
  const steps = [
    [FaDatabase, 'Data up to midnight', 'Past readings only. Nothing from the forecast day is used.', C.accent1],
    [FaChartLine, 'Forecast the next 24 hours', 'One temperature for every 15 minutes.', C.accent2],
    [FaSnowflake, 'Plan the cooling ahead', 'Save energy and keep equipment within safe limits.', C.accent1],
  ];
  for (let i = 0; i < steps.length; i++) {
    const y = 0.75 + i * 1.45;
    s.addShape(pres.ShapeType.ellipse, { x: 5.75, y, w: 0.85, h: 0.85, fill: { color: steps[i][3] }, line: { color: steps[i][3] }, objectName: 'Step circle ' + (i + 1) });
    s.addImage({ data: await icon(steps[i][0], 'FFFFFF'), x: 5.97, y: y + 0.22, w: 0.41, h: 0.41, altText: steps[i][1] });
    s.addText(steps[i][1], { x: 6.85, y: y - 0.02, w: 2.6, h: 0.35, fontSize: 16, bold: true, color: C.background1, margin: 0, isTextBox: true });
    s.addText(steps[i][2], { x: 6.85, y: y + 0.36, w: 2.6, h: 0.6, fontSize: 12, color: C.accent5, margin: 0, isTextBox: true, valign: 'top' });
    if (i < 2) s.addShape(pres.ShapeType.line, { x: 6.175, y: y + 0.9, w: 0, h: 0.5, line: { color: HEX.soft, width: 1.5, dashType: 'dash' }, objectName: 'Connector ' + (i + 1) });
  }
  s.addNotes('GOAL. Data centres adjust cooling after temperatures rise. We forecast the next 24 hours at midnight, a temperature for every 15 minutes, so cooling can be planned ahead: energy saved, equipment inside safe limits. ' +
    'All results use only data that is known at forecast time (nothing measured on the forecast day), which is how it would work in operation. The usual way of testing makes forecasts look 1.4 to 2.7 times more accurate than they would be in real use. ' +
    'We tested on six data sets: Marconi A2, Marconi100, Frontier, Melbourne DC1, Melbourne DC2 and a published study (Kula et al. 2025).');

  // ------------------------------------------------------------------ 2. scope and protocol
  pres.addSection({ title: 'Scope' });
  s = pres.addSlide({ masterName: 'LIGHT', sectionTitle: 'Scope' });
  label(s, 'WHAT WE DID', C.accent1);
  s.addText('A realistic, like-for-like comparison', { placeholder: 'title' });
  const cards = [
    ['Usual way of testing', C.accent5, C.text1, ['Lets the model see data from the day it is forecasting', 'Not available in real operation', 'Forecasts look 1.4\u20132.7\u00d7 more accurate than they are']],
    ['Our way of testing', C.accent2, C.background1, ['Past data only: nothing from the forecast day', 'Settings chosen on validation days, test days scored once', 'Same rules for every model on every data set']],
  ];
  cards.forEach((c, i) => {
    const x = 0.6 + i * 2.95;
    s.addShape(pres.ShapeType.roundRect, { x, y: 1.55, w: 2.8, h: 3.3, rectRadius: 0.08, fill: { color: c[1] }, line: { color: c[1] }, objectName: 'Card ' + (i + 1) });
    s.addText(c[0], { x: x + 0.2, y: 1.7, w: 2.4, h: 0.4, fontSize: 16, bold: true, color: c[2], margin: 0, isTextBox: true });
    c[3].forEach((t, j) => s.addText(t, { x: x + 0.2, y: 2.3 + j * 0.85, w: 2.4, h: 0.75, fontSize: 12, color: c[2], margin: 0, isTextBox: true, valign: 'top' }));
  });
  const nums2 = [['6', 'data sets: five data centres and one published study', C.accent1],
                 ['18', 'test settings: 6 data sets \u00d7 3 scenarios of how much history is known', C.accent2],
                 ['14', 'models ranked on all of them: ours, standard machine learning and literature methods', C.accent1]];
  for (let i = 0; i < nums2.length; i++) {
    const y = 1.5 + i * 1.12;
    s.addText(nums2[i][0], { x: 6.7, y, w: 2.8, h: 0.55, fontSize: 36, bold: true, color: nums2[i][2], margin: 0, isTextBox: true });
    s.addText(nums2[i][1], { x: 6.7, y: y + 0.55, w: 2.8, h: 0.5, fontSize: 12, color: HEX.ink, margin: 0, isTextBox: true, valign: 'top' });
    if (i < 2) s.addShape(pres.ShapeType.line, { x: 6.7, y: y + 1.07, w: 2.8, h: 0, line: { color: HEX.line, width: 1 }, objectName: 'Rule ' + (i + 1) });
  }
  s.addNotes('WHAT WE DID. The usual way of testing a forecaster lets it see measurements from the day it is forecasting; in real operation these do not exist at midnight, so such tests make forecasts look 1.4 to 2.7 times more accurate than they are. ' +
    'We rebuilt the comparison so that only past data is used. Settings are chosen on validation days only, the test days are scored once, and every model gets the same rules (100 tuning trials plus a 12-point sweep). ' +
    'It covers five data-centre data sets (Marconi A2, Marconi100, Frontier, Melbourne DC1, Melbourne DC2) and the published study of Kula et al. 2025, each in three scenarios: S1 = 7 days of history, S2 = 7 days plus calendar, S3 = 1 day plus calendar. That is 18 test settings. ' +
    'The ranking on the next slide covers the 14 distinct models that were run on all six data sets (our models, standard machine learning such as XGBoost, TiDE and TSMixer, and the literature methods LFM and KAF). Our RSMix models and LightGBM were run on some data sets only and are left out of that ranking.');

  // ------------------------------------------------------------------ 3. ranking of all models
  pres.addSection({ title: 'Ranking' });
  s = pres.addSlide({ masterName: 'LIGHT', sectionTitle: 'Ranking' });
  label(s, 'HOW THE MODELS COMPARE', C.accent1);
  s.addText('Our models lead, by small margins', { placeholder: 'title' });
  const M = [['RA-FSF v10', 0.2820, 1], ['LS-FSF', 0.2846, 1], ['FSF-GB', 0.2868, 1], ['FSF-Cell', 0.2876, 1], ['SigMem', 0.2883, 1], ['FSF-GB2', 0.2887, 1], ['PPR', 0.2905, 1],
             ['FSF-Obs', 0.2906, 1], ['FSF-0', 0.2922, 1], ['XGBoost', 0.2988, 0], ['TiDE', 0.2999, 0], ['KAF', 0.3017, 0], ['LFM', 0.3048, 0], ['TSMixer', 0.3125, 0]];
  const pct = M.map((m) => Math.round((m[1] / 0.2820 - 1) * 1000) / 10);
  s.addText('Average error over all 18 settings, as % above the lowest (0 = lowest)', { x: 0.6, y: 1.45, w: 5.6, h: 0.3, fontSize: 13, bold: true, color: C.text1, margin: 0, isTextBox: true });
  s.addChart(pres.charts.BAR, [{ name: 'Error above the lowest', labels: M.map((m) => m[0]), values: pct }], {
    x: 0.5, y: 1.75, w: 5.9, h: 3.4, barDir: 'bar', barGapWidthPct: 35, catAxisOrientation: 'maxMin', showLegend: false,
    chartColors: M.map((m) => (m[2] ? HEX.orange : HEX.grey)),
    showValue: true, dataLabelPosition: 'outEnd', dataLabelFontSize: 10, dataLabelColor: HEX.ink, dataLabelFormatCode: '0.0"%"', dataLabelFontFace: '+mn-lt',
    valAxisMinVal: 0, valAxisMaxVal: 13, valAxisHidden: true, valGridLine: { style: 'none' }, catGridLine: { style: 'none' },
    catAxisLabelColor: HEX.ink, catAxisLabelFontSize: 10, catAxisLabelFontFace: '+mn-lt',
  });
  s.addShape(pres.ShapeType.rect, { x: 6.7, y: 1.6, w: 0.18, h: 0.18, fill: { color: HEX.orange }, line: { color: HEX.orange } });
  s.addText('Our models', { x: 6.95, y: 1.55, w: 2.4, h: 0.28, fontSize: 11, color: HEX.ink, margin: 0, isTextBox: true, valign: 'middle' });
  s.addShape(pres.ShapeType.rect, { x: 6.7, y: 1.92, w: 0.18, h: 0.18, fill: { color: HEX.grey }, line: { color: HEX.grey } });
  s.addText('Standard machine learning and literature methods', { x: 6.95, y: 1.87, w: 2.5, h: 0.4, fontSize: 11, color: HEX.ink, margin: 0, isTextBox: true, valign: 'top' });
  const n3 = [['0\u20134%', 'our nine models are within 4% of each other, with the new model lowest', C.accent1],
              ['6\u201311%', 'higher error for XGBoost, TiDE, KAF, LFM and TSMixer', C.accent4],
              ['9 of 15', 'temperature tests in the top 3 for the new model (first in 2)', C.accent2]];
  for (let i = 0; i < n3.length; i++) {
    const y = 2.4 + i * 0.95;
    s.addText(n3[i][0], { x: 6.7, y, w: 2.8, h: 0.45, fontSize: 28, bold: true, color: n3[i][2], margin: 0, isTextBox: true });
    s.addText(n3[i][1], { x: 6.7, y: y + 0.45, w: 2.8, h: 0.42, fontSize: 11, color: HEX.ink, margin: 0, isTextBox: true, valign: 'top' });
  }
  s.addNotes('HOW THE MODELS COMPARE. Each bar is a model\u2019s average normalised error over all 18 test settings, shown as how many percent it is above the lowest one. Lower is better. ' +
    'Our nine models are within 4 percent of each other; the new RA-FSF (version 10) is lowest at 0.2820, followed by our earlier LS-FSF at 0.2846. XGBoost, TiDE, KAF, LFM and TSMixer are 6 to 11 percent higher. ' +
    'Honest reading: the lead over our own earlier models is small (0.1 to 3.6 percent) and, after correction for multiple tests, not statistically significant; test periods are only 22 to 147 days. The lead over the standard machine-learning models is larger, but not significant either. We do not claim to be best. ' +
    'Version 10 is in the top 3 in 9 of the 15 temperature tests and first in two (Melbourne DC2 scenario 2 and, on the published study, scenario 3). Weak spots: Melbourne DC2 scenario 3 and Frontier scenario 3 (LightGBM wins), Marconi100 scenario 3, Marconi A2 scenarios 1 and 2. ' +
    'Note: RSMix-H/F and LightGBM were not run on all data sets, so they are not in this ranking.');

  // ------------------------------------------------------------------ 1b. mechanism
  pres.addSection({ title: 'Method' });
  s = pres.addSlide({ masterName: 'LIGHT', sectionTitle: 'Method' });
  label(s, 'HOW IT WORKS', C.accent1);
  s.addText('One model, four simple steps', { placeholder: 'title' });
  const bw = 1.95, gap = 0.333, by = 1.55, bh = 2.0;
  const boxes = [
    ['1', 'Past data only', 'Last day\u2019s temperatures, recent averages, workload, power and calendar, all measured against the latest reading.', C.background2, C.text1, C.accent2],
    ['2', 'Physics shape', 'A closed-form physics model draws the typical shape of the next 24 hours. No training, seconds on a CPU.', C.accent2, C.background1, C.accent1],
    ['3', 'Learned corrections', 'Two simple fits fix its two main mistakes: the day\u2019s overall level and the shape of the day.', C.accent1, C.text1, C.text2],
    ['4', 'First-hours anchor', 'The first hours are pulled towards the latest reading, fading out over 0\u20138 hours.', C.background2, C.text1, C.accent2],
  ];
  boxes.forEach((b, i) => {
    const x = 0.6 + i * (bw + gap);
    s.addShape(pres.ShapeType.roundRect, { x, y: by, w: bw, h: bh, rectRadius: 0.08, fill: { color: b[3] }, line: { color: b[3] }, objectName: 'Step box ' + b[0] });
    s.addShape(pres.ShapeType.ellipse, { x: x + 0.15, y: by + 0.15, w: 0.4, h: 0.4, fill: { color: b[5] }, line: { color: b[5] }, objectName: 'Step number ' + b[0] });
    s.addText(b[0], { x: x + 0.15, y: by + 0.15, w: 0.4, h: 0.4, align: 'center', valign: 'middle', fontSize: 14, bold: true, color: C.background1, margin: 0, isTextBox: true });
    s.addText(b[1], { x: x + 0.65, y: by + 0.15, w: bw - 0.75, h: 0.4, fontSize: 14, bold: true, color: b[4], margin: 0, isTextBox: true, valign: 'middle' });
    s.addText(b[2], { x: x + 0.15, y: by + 0.7, w: bw - 0.3, h: bh - 0.8, fontSize: 12, color: b[4], margin: 0, isTextBox: true, valign: 'top' });
    if (i < 3) s.addShape(pres.ShapeType.line, { x: x + bw + 0.04, y: by + bh / 2, w: gap - 0.08, h: 0, line: { color: HEX.teal, width: 2, endArrowType: 'triangle' }, objectName: 'Arrow ' + (i + 1) });
  });
  s.addShape(pres.ShapeType.roundRect, { x: 0.6, y: 3.75, w: 8.8, h: 0.45, rectRadius: 0.08, fill: { color: C.text2 }, line: { color: C.text2 }, objectName: 'Output' });
  s.addText('Result: 96 temperatures for the next 24 hours, one every 15 minutes', { x: 0.6, y: 3.75, w: 8.8, h: 0.45, align: 'center', valign: 'middle', fontSize: 14, bold: true, color: C.background1, margin: 0, isTextBox: true });
  s.addShape(pres.ShapeType.roundRect, { x: 0.6, y: 4.35, w: 8.8, h: 0.75, rectRadius: 0.08, fill: { color: C.background2 }, line: { color: C.accent5, width: 1 }, objectName: 'Safety rule' });
  s.addText([
    { text: 'Safety rule: ', options: { bold: true, color: HEX.teal } },
    { text: 'every setting is chosen on past weeks only. A correction is used only if it beats the plain physics model on most of those weeks; otherwise the model falls back to physics alone. Refit every day (level) and every 14 days (shape).', options: { color: HEX.ink } },
  ], { x: 0.8, y: 4.35, w: 8.4, h: 0.75, fontSize: 12, margin: 0, isTextBox: true, valign: 'middle' });
  s.addNotes('HOW IT WORKS (RA-FSF, the latest model). Step 1: at midnight we use only past data: the last day\u2019s temperature profile and recent averages (last hour, 6 hours, day) measured relative to the latest reading, the workload and power drivers relative to their own recent average, and the calendar. ' +
    'Step 2: the base is FSF, a physics-derived closed-form model (a signature of the time path, one ridge fit shared across the 96 steps, about 40 to 140 parameters). It needs no training run and fits in seconds on a CPU; it draws the typical shape of the next 24 hours. ' +
    'Step 3: two simple ridge regressions correct its two main mistakes: the day\u2019s overall level (one number) and the within-day shape error (96 values). The shape correction is learned from out-of-sample errors (cross-fitted in time), and recent days count more than old ones. ' +
    'Step 4: an initial-condition anchor pulls the first hours towards the latest reading, fading out with a time constant of 0 to 8 hours; this fixed the first hour, where we used to be worse than simply repeating the last reading. ' +
    'Safety rule: all settings (how much history counts, correction strength, anchor) are chosen on rolling validation weeks that come before the test, never on test data. A correction is used only if it beats plain FSF by at least 1 percent on most of those weeks; otherwise the model is plain FSF. The level correction is refit every day and the shape model every 14 days. ' +
    'We also tried nonlinear, outlier-robust, pooled and analog-day extensions (versions 11 to 16): validation did not select them, or they were worse on test, so the model above is unchanged.');

  // ------------------------------------------------------------------ 5. versus published and compute
  pres.addSection({ title: 'Published' });
  s = pres.addSlide({ masterName: 'LIGHT', sectionTitle: 'Published' });
  label(s, 'VERSUS THE PUBLISHED STUDY', C.accent1);
  s.addText('Beats published results, at far lower compute', { placeholder: 'title' });
  s.addText('Dataset: Kula et al. 2025 (published study). Forecast error, lower is better', { x: 0.6, y: 1.45, w: 5.7, h: 0.3, fontSize: 13, bold: true, color: C.text1, margin: 0, isTextBox: true });
  const cats = ['S1: 7-day history', 'S2: 7 days + calendar', 'S3: 1 day + calendar'];
  s.addChart(pres.charts.BAR, [
    { name: 'Published study', labels: cats, values: [0.132, 0.132, 0.127] },
    { name: 'Our best earlier model', labels: cats, values: [0.1178, 0.1131, 0.1126] },
    { name: 'New model (RA-FSF v10)', labels: cats, values: [0.1230, 0.1227, 0.1118] },
  ], {
    x: 0.5, y: 1.75, w: 5.8, h: 3.05, barDir: 'col', barGrouping: 'clustered', barGapWidthPct: 55,
    chartColors: [HEX.grey, HEX.teal, HEX.orange], showLegend: true, legendPos: 'b', legendFontSize: 11, legendColor: HEX.ink, legendFontFace: '+mn-lt',
    showValue: true, dataLabelPosition: 'outEnd', dataLabelFontSize: 10, dataLabelColor: HEX.ink, dataLabelFormatCode: '0.000', dataLabelFontFace: '+mn-lt',
    valAxisMinVal: 0, valAxisMaxVal: 0.16, valAxisHidden: true, valGridLine: { style: 'none' }, catGridLine: { style: 'none' },
    catAxisLabelColor: HEX.ink, catAxisLabelFontSize: 11, catAxisLabelFontFace: '+mn-lt',
  });
  const nums = [
    ['7\u201312%', 'lower error than the published study, in all three scenarios', C.accent1],
    ['6\u201367\u00d7', 'less compute than the other trained models on Marconi A2; CPU only, no GPU', C.accent2],
    ['+4.3%', 'in the first hour against the best other model (it was \u22127.5% before the fix)', C.accent1],
  ];
  for (let i = 0; i < nums.length; i++) {
    const y = 1.5 + i * 1.12;
    s.addText(nums[i][0], { x: 6.6, y, w: 2.9, h: 0.55, fontSize: 36, bold: true, color: nums[i][2], margin: 0, isTextBox: true });
    s.addText(nums[i][1], { x: 6.6, y: y + 0.55, w: 2.9, h: 0.45, fontSize: 12, color: HEX.ink, margin: 0, isTextBox: true, valign: 'top' });
    if (i < 2) s.addShape(pres.ShapeType.line, { x: 6.6, y: y + 1.04, w: 2.9, h: 0, line: { color: HEX.line, width: 1 }, objectName: 'Rule ' + (i + 1) });
  }
  s.addText('Our earlier RSMix models are still ahead on S1 and S2; the new model is ahead only on S3 (by 0.7%, not significant). Error = daily forecast error divided by the data set\u2019s spread (N-RMSE).', { x: 0.6, y: 4.82, w: 8.8, h: 0.34, fontSize: 10, color: HEX.grey, margin: 0, isTextBox: true, valign: 'top' });
  s.addNotes('VERSUS THE PUBLISHED STUDY. The chart is ONE data set, the published study of Kula et al. 2025, with its three scenarios. Error is the daily forecast error divided by the data set\u2019s spread; lower is better. ' +
    'Against the published numbers the new model has 7 to 12 percent lower error in all three scenarios (its version 1: 9 to 14 percent). Our own earlier RSMix models are still ahead on S1 and S2 (0.1178 and 0.1131 against 0.1230 and 0.1227); on S3 the new model is ahead by 0.7 percent, not significant. So it does NOT beat everything. ' +
    'Why it is still worth presenting: it is one closed-form model with no trainable parameters that runs on a CPU in minutes, while the other trained models take from about 15 minutes to 3 hours on Marconi A2 (tuning included): TiDE 0.26 h, TSMixer 0.38 h, RF 0.86 h, XGBoost 1.47 h, RSMix-CPL 1.51 h, LightGBM 2.53 h, RSMix-H 3.01 h, against 162 s for the new model: 6 to 67 times more compute. ' +
    'It also fixes the first hour of the forecast: before the fix it was 7.5 percent worse than the best other model in the first hour, now 4.3 percent better.');

  // ------------------------------------------------------------------ 4. what limits us / what we need
  pres.addSection({ title: 'Next' });
  s = pres.addSlide({ masterName: 'DARK', sectionTitle: 'Next' });
  label(s, 'WHAT LIMITS US, AND WHAT WE NEED', C.accent1);
  s.addText('What limits us is information', { placeholder: 'title' });
  s.addText('Share of the forecast error that comes from inputs nobody tells the model at midnight', { x: 0.6, y: 1.5, w: 4.7, h: 0.55, fontSize: 14, bold: true, color: C.background1, margin: 0, isTextBox: true, valign: 'top' });
  s.addChart(pres.charts.BAR, [{ name: 'Share of error', labels: ['Marconi A2', 'Melbourne DC2', 'Frontier', 'Melbourne DC1', 'Marconi100'], values: [93, 60, 40, 13, 9] }], {
    x: 0.5, y: 2.1, w: 4.9, h: 2.65, barDir: 'bar', barGapWidthPct: 45, chartColors: [HEX.orange], catAxisOrientation: 'maxMin', showLegend: false,
    showValue: true, dataLabelPosition: 'outEnd', dataLabelFontSize: 12, dataLabelColor: 'FFFFFF', dataLabelFormatCode: '0"%"', dataLabelFontFace: '+mn-lt',
    valAxisMinVal: 0, valAxisMaxVal: 110, valAxisHidden: true, valGridLine: { style: 'none' }, catGridLine: { style: 'none' },
    catAxisLabelColor: 'FFFFFF', catAxisLabelFontSize: 12, catAxisLabelFontFace: '+mn-lt',
  });
  s.addText('Middle of the measured range for each data set. When set-points are known in advance, error on Marconi A2 falls 21\u201324% below tree models given the same plan.', { x: 0.6, y: 4.78, w: 4.8, h: 0.4, fontSize: 10, color: HEX.soft, margin: 0, isTextBox: true, valign: 'top' });
  const asks = [
    ['Data from NPCI', 'Set-points, load forecast and event calendar for four sites, at least 60 days (6 months preferred).'],
    ['A decision', 'Which model version to present as the headline. The versions differ by only 2.3% in average error.'],
    ['A go-ahead', 'Re-run the other models at 48-hour and 7-day horizons so the longer forecasts can be ranked.'],
  ];
  for (let i = 0; i < asks.length; i++) {
    const y = 1.5 + i * 1.12;
    s.addShape(pres.ShapeType.ellipse, { x: 5.8, y, w: 0.5, h: 0.5, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: 'Number ' + (i + 1) });
    s.addText(String(i + 1), { x: 5.8, y, w: 0.5, h: 0.5, align: 'center', valign: 'middle', fontSize: 16, bold: true, color: C.text2, margin: 0, isTextBox: true });
    s.addText(asks[i][0], { x: 6.5, y: y - 0.03, w: 3.0, h: 0.3, fontSize: 16, bold: true, color: C.background1, margin: 0, isTextBox: true });
    s.addText(asks[i][1], { x: 6.5, y: y + 0.3, w: 3.0, h: 0.7, fontSize: 12, color: C.accent5, margin: 0, isTextBox: true, valign: 'top' });
  }
  s.addNotes('WHAT LIMITS US. The bars show how much of the forecast error comes from inputs that are not known at midnight, such as cooling set-points and the workload of the coming day. ' +
    'On Marconi A2 it is about 93 percent, so no model working from past data can do much better there; on Marconi100 it is only about 9 percent. ' +
    'We tried six further versions (nonlinear, outlier-robust, pooled across data sets, analog days) and none improved the results: the model is limited by what it is told, not by how it is fitted. ' +
    'WHAT WE NEED. 1) Data from NPCI sites (Hyderabad, Chennai, Mumbai, Gurugram) with set-points, load forecast and event calendar: this is the main route to better results on A2, DC2 and Frontier, and to validating on NPCI\'s own data centres. ' +
    '2) A decision on which version to present as the headline. 3) A go-ahead to re-run the other models at 48-hour and 7-day horizons: at those horizons our model already has up to 7 percent lower error than the closed-form baseline on A2 (7-day), but we cannot yet rank it against the other models.');

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log('written', OUT);
})();
