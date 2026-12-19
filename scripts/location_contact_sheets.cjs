// Review original images before looking at the control scores.
const {chromium}=require('playwright'),fs=require('fs'),path=require('path'),url=require('url'),assert=require('node:assert/strict');
(async()=>{
const dir=path.resolve(process.argv[2]||'outputs/location_controls_v2');
const data=JSON.parse(fs.readFileSync(path.join(dir,'index.json'),'utf8'));
const records=JSON.parse(fs.readFileSync('data/processed/protocol_v1_features_20261130/records.json','utf8'));
const browser=await chromium.launch({executablePath:process.env.CHROME_PATH||undefined,headless:true});
try{
const page=await browser.newPage({viewport:{width:1500,height:900}});
const out=path.join(dir,'contact');fs.mkdirSync(out,{recursive:true});
const words=Object.keys(data.plan.review);
for(const [i,w] of words.entries()){
 const ids=data.ids.filter(id=>data.labels[id.split('/')[2]]===w);
 assert.equal(ids.length,8);
 const sets=ids.map(id=>records.filter(r=>r.member.startsWith(id+'/')).sort((a,b)=>a.frame_index-b.frame_index));
 const cols=Math.max(...sets.map(a=>a.length));
 const html='<meta charset="utf-8"><style>body{background:white;margin:0;width:'+(80*cols+48)+'px;font:14px Arial}section{display:flex;margin-bottom:3px}b{width:44px;text-align:center;padding-top:30px}span{text-align:center;width:80px}img{display:block;width:79px;height:79px}</style>'+sets.map((seq,j)=>'<section><b>'+ids[j].split('/')[0].slice(-2)+'</b>'+seq.map(r=>'<span><img src="'+url.pathToFileURL(path.resolve(r.path)).href+'">'+(r.frame_index+1)+'</span>').join('')+'</section>').join('');
 const file=path.join(out,i+'.html');
 fs.writeFileSync(file,html);
 await page.goto(url.pathToFileURL(file).href);
 await page.evaluate(()=>Promise.all(Array.from(document.images,im=>im.decode())));
 await page.locator("body").screenshot({path:path.join(out,i+'.png')});
 console.log(i,w,sets.map(x=>x.length).join(','));
}
}finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
