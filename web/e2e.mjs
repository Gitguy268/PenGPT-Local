// End-to-end check of the page in Chromium: draw three words, write in that hand, mix, write again, every export, a saved hand, a photo.
// node web/e2e.mjs <page url> [photo.jpg]   (playwright-core from PLAYWRIGHT or installed beside this file; a browser binary from CHROMIUM)
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

const {chromium} = await import(process.env.PLAYWRIGHT || 'playwright-core')
const [url, photo] = process.argv.slice(2)
const out = fs.mkdtempSync(path.join(os.tmpdir(), 'pengpt-e2e-'))
const browser = await chromium.launch({args: ['--enable-unsafe-webgpu', '--use-angle=metal'], executablePath: process.env.CHROMIUM || undefined})
const page = await (await browser.newContext({acceptDownloads: true, viewport: {width: 1100, height: 900}})).newPage()
const errors = []
page.on('pageerror', e => errors.push(e.message))
const check = (ok, what) => {
  console.log(`${ok ? 'ok ' : 'FAIL'} ${what}`)
  if (!ok) process.exitCode = 1
}
const written = () => page.waitForFunction(() => / in \d/.test(document.getElementById('status').textContent), null, {timeout: 120000})
const ink = () => page.$$eval('#page path', ps => ps.map(p => p.getAttribute('d')).join('|'))
const save = async id => {
  const [d] = await Promise.all([page.waitForEvent('download'), page.click('#' + id)])
  const file = path.join(out, d.suggestedFilename())
  await d.saveAs(file)
  return fs.readFileSync(file)
}

await page.goto(url)
await page.waitForFunction(() => document.getElementById('hand').length > 1, null, {timeout: 120000})
await page.click('#copy summary')
for (const [i, word] of ['mum', 'nun', 'man'].entries()) {
  const box = await (await page.$$('#boxes canvas'))[i].boundingBox()
  const y = f => box.y + box.height * f
  await page.mouse.move(box.x + box.width * 0.1, y(0.68))
  await page.mouse.down()
  for (let k = 0; k <= 60; k++) await page.mouse.move(box.x + box.width * (0.1 + 0.5 * k / 60), y(0.68 - 0.25 * Math.abs(Math.sin(k / 60 * 3 * Math.PI))))
  await page.mouse.up()
  await (await page.$$('#boxes input'))[i].fill(word)
}
check(await page.$eval('#hand', s => s.value) === '', 'drawing words picks my hand')
await page.fill('#text', 'hello there friend')
await written()
const first = await ink()
check(first.length > 100, `writes in the drawn hand (${(await page.$$('#page path')).length} strokes)`)
await page.click('#rewrite')
await written()
check((await ink()) !== first, 'write again gives different letters')
const writer = await page.$eval('#hand', s => s.options[2].value)
await page.selectOption('#other', writer)
await page.waitForSelector('#mixing:not([hidden])')
await written()
check((await ink()).length > 100, `mixes in a second hand (${writer})`)
await page.check('#wobble')
await written()
check((await page.$$('#page line')).length >= 3, 'lined page')
const svg = (await save('save')).toString()
check(svg.startsWith('<svg') && svg.includes('<path'), 'save svg')
const png = await save('png')
check(png.subarray(1, 4).toString() === 'PNG' && png.length > 5000, `save png (${png.length} bytes)`)
const movie = (await save('movie')).toString()
check(movie.includes('@keyframes') && movie.includes('animation-delay'), 'animated svg')
const gcode = (await save('gcode')).toString().split('\n')
check(gcode.includes('G21') && gcode.filter(l => l === 'G1 Z0 F800').length > 10, `g-code (${gcode.length} lines)`)
const plot = (await save('plot')).toString()
check(plot.includes('width="210mm"') && plot.includes('<path'), 'plotter svg')
await page.click('#replay')
check(await page.$$eval('#page path', ps => ps.some(p => !p.getAttribute('d'))), 'replay starts from a blank page')
const hand = JSON.parse(await save('keep'))
check(hand.words.length === 3 && hand.words[0].text === 'mum', 'save hand')
fs.writeFileSync(path.join(out, 'hand.json'), JSON.stringify(hand))
await page.click('#clear')
await page.setInputFiles('#handfile', path.join(out, 'hand.json'))
check(await page.waitForFunction(() => document.querySelector('#boxes input').value === 'mum', null, {timeout: 5000}).then(() => true, () => false), 'open hand')
await page.reload()
await page.waitForFunction(() => document.getElementById('hand').length > 1, null, {timeout: 120000})
check(await page.$eval('#hand', s => s.value) === '', 'the hand is kept across visits')
if (photo) {
  await page.click('#copy summary')
  await page.setInputFiles('#picture', photo)
  const t = Date.now()
  await page.waitForFunction(() => /^read |could not|no word/.test(document.getElementById('said').textContent), null, {timeout: 900000})
  const said = await page.$eval('#said', e => e.textContent)
  check(said.startsWith('read '), `photo: ${said} (${Math.round((Date.now() - t) / 1000)} s)`)
  await written()
  check((await ink()).length > 100, 'writes in the hand read from the photo')
}
await page.screenshot({path: path.join(out, 'page.png'), fullPage: true})
check(!errors.length, `no page errors ${errors.join('; ')}`)
console.log(`files in ${out}`)
await browser.close()
