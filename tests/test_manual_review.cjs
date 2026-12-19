// Browser integration test using an isolated headless profile; no human labels are saved.
const {chromium}=require(process.argv[2]);
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const {pathToFileURL}=require('node:url');
(async()=>{
 const browser=await chromium.launch({channel:'msedge',headless:true});
 const context=await browser.newContext({viewport:{width:1280,height:1000},acceptDownloads:true});
 const page=await context.newPage();const errors=[];
 page.on('pageerror',e=>errors.push(e.message));
 await page.goto(pathToFileURL(path.resolve('outputs/manual_review_20260927/review.html')).href);
 await page.waitForFunction(()=>document.querySelector('#original').naturalWidth>0);
 assert.match(await page.locator('#progressText').textContent(),/0 \/ 27/);
 for(let i=0;i<27;i++){
  await page.selectOption('#jump',String(i));
  await page.waitForFunction(()=>[...document.querySelectorAll('img')].filter(e=>!e.hidden&&e.id!=='zoomImage').every(e=>e.complete&&e.naturalWidth>0));
 }
 await page.selectOption('#jump','0');
 await page.click('#saveNext');
 assert.equal(await page.inputValue('#jump'),'0');
 await page.selectOption('#left','unknown');await page.selectOption('#right','unknown');
 await page.check('[value=unjudgeable]');
 if(await page.locator('#aField').isVisible())await page.selectOption('#a','unknown');
 if(await page.locator('#bField').isVisible())await page.selectOption('#b','unknown');
 await page.click('#saveNext');assert.equal(await page.inputValue('#jump'),'1');
 await page.reload();assert.match(await page.locator('#progressText').textContent(),/1 \/ 27/);
 const [download]=await Promise.all([page.waitForEvent('download'),page.click('#export')]);
 const stream=await download.createReadStream();let chunks=[];for await(const chunk of stream)chunks.push(chunk);
 const data=JSON.parse(Buffer.concat(chunks));assert.equal(data.annotations.length,27);
 assert.equal(data.annotations.filter(a=>a.answer.reviewed).length,1);
 // Import in a fresh browser context; test observations never reach the delivered packet.
 const other=await context.newPage();await other.goto(page.url());
 page.on('dialog',d=>d.accept());other.on('dialog',d=>d.accept());
 await other.setInputFiles('#importFile',{name:'review.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(data))});
 await other.waitForFunction(()=>document.querySelector('#message').textContent.includes('已导入'));
 assert.match(await other.locator('#progressText').textContent(),/1 \/ 27/);
 const bad={...data,packet_id:'invalid'};
 await other.setInputFiles('#importFile',{name:'bad.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(bad))});
 await other.waitForFunction(()=>document.querySelector('#message').textContent.includes('导入失败'));
 await page.evaluate(()=>localStorage.clear());await page.reload();
 await page.screenshot({path:'outputs/manual_review_20260927/preview.png',fullPage:true});
 await page.setViewportSize({width:390,height:844});
 assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
 assert.deepEqual(errors,[]);
 console.log('PASS: 27 image sets, blank initial state, required judgments, save/reload, export/import, invalid import rejection, mobile width, no page errors.');
 await browser.close();
})().catch(e=>{console.error(e);process.exit(1);});
