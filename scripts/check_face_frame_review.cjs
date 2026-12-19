// Browser smoke test and export of the four review sheets.
const {chromium}=require('playwright'),path=require('path'),url=require('url');
const assert=require('node:assert/strict');
(async()=>{
const browser=await chromium.launch({executablePath:process.env.CHROME_PATH||undefined,headless:true});
try{
const dir=path.resolve(process.argv[2]||'outputs/face_frame_review_v2');
const page=await browser.newPage({viewport:{width:1380,height:975}});
const errors=[];
page.on('pageerror',e=>errors.push(e.message));
await page.goto(url.pathToFileURL(path.join(dir,'index.html')).href);
await page.evaluate(()=>Promise.all(imgs.map(im=>im.decode())));
await page.screenshot({path:path.join(dir,'preview.png'),fullPage:true});
assert.match(await page.locator('#note').innerText(),/口、下脸/);
await page.click('#next');
assert.match(await page.locator('#count').innerText(),/11 \/ 20/);
await page.selectOption('#person','09');
await page.selectOption('#method','e8');
await page.selectOption('#boxes','all');
await page.check('#bones');
await page.click('#play');
await page.waitForFunction(()=>timer!==null);
await page.click('#play');
await page.click('#jump button:first-child');
await page.uncheck('#bones');
const fs=require('fs');
const cards=await page.evaluate(async()=>{
let sheets=[],count=0;
for(const w of words){
 const canvas=document.createElement('canvas');canvas.width=1200;canvas.height=8*136+70;
 const c=canvas.getContext('2d');c.fillStyle='#eff4f6';c.fillRect(0,0,1200,canvas.height);c.textBaseline='middle';
 c.font='bold 21px Microsoft YaHei';c.fillStyle='#153649';c.fillText(w+'   /   E6  ·  '+(w==='头'?'头顶上方＋上脸':w==='脸'?'上脸至耳七区':w+'部')+'    /    逐人复核帧与相邻动作',15,26);
 c.font='13px Microsoft YaHei';['编号 / 帧','原图','前两帧','前一帧','选中帧','后一帧','后两帧','最高权重区','关注权重'].forEach((t,i)=>c.fillText(t,[16,155,300,443,582,720,860,970,1100][i],55));
 for(let r=0;r<8;r++){
  let p=DATA.people[r];select(w,p);await Promise.all(imgs.map(im=>im.decode()));let k=idx;
  if(w==='口'&&p==='09')k=7;
  if(w==='头'&&p==='09')k=5;
  const y=70+136*r;c.fillStyle='#193548';c.font='bold 15px Microsoft YaHei';c.fillText(p+'   /   '+(k+1),16,y+60);
  c.drawImage(imgs[k],118,y,126,126);
  for(let j=-2;j<=2;j++){
   if(k+j<0||k+j>=imgs.length)continue;
   show(k+j);let x=260+(j+2)*140;
   c.drawImage($('view'),x,y,126,126);if(j===0){c.strokeStyle='#006c65';c.lineWidth=3;c.strokeRect(x-2,y-2,130,130)}
  }
  show(k);const h=focus(frame,0)>focus(frame,1)?0:1;
  c.fillStyle='#16354c';c.fillText(names[leading(frame,h)]||(frame.hands[h]?'全零':'缺手'),970,y+48);c.fillText(pct(focus(frame,h)),1100,y+48);
  c.font='13px Microsoft YaHei';c.fillStyle='#9d4414';c.fillText($('flag').textContent,970,y+82);
  for(const m of ['e5','e6','e8']){method=m;for(let j=0;j<imgs.length;j++){
   show(j);if(!imgs[j].naturalWidth||$('bars').children.length!==16||$('range').value!=j+1)throw Error('invalid frame');count++
  }}method='e6'
 }
 sheets.push(canvas.toDataURL().split(',')[1])
}return {sheets,count}});
console.log('checked frames',cards.count);
cards.sheets.forEach((s,i)=>fs.writeFileSync(path.join(dir,['nose','head','mouth','face'][i]+'.png'),Buffer.from(s,'base64')));
assert.equal(cards.count,1437);
assert.deepEqual(errors,[]);
} finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
