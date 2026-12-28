"""Small dependency-free browser interface for local Voxa instances."""

INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Voxa Vision</title>
<style>
:root{color-scheme:light dark;font:16px system-ui,sans-serif}
body{max-width:760px;margin:0 auto;padding:24px;line-height:1.5}
main{border:1px solid color-mix(in srgb,CanvasText 20%,transparent);border-radius:16px;padding:22px}
h1{margin-top:0}label{display:block;margin:14px 0 5px;font-weight:600}
input,select,button{font:inherit;padding:10px;border-radius:8px;max-width:100%}
input[type=file]{width:100%;box-sizing:border-box}
input[type=password],input[type=url]{width:100%;box-sizing:border-box}
button{margin-top:18px;cursor:pointer}
#status{white-space:pre-wrap;margin-top:20px;padding:12px;border-radius:8px;background:color-mix(in srgb,CanvasText 7%,Canvas)}
a{display:inline-block;margin-top:12px}
small{opacity:.75}
</style>
</head>
<body>
<main>
<h1>Voxa Vision</h1>
<p>Upload a video or audio file, choose the transcription language, and receive a timestamped evidence package when processing finishes.</p>
<form id="job-form">
<label for="file">Media file</label>
<input id="file" name="file" type="file" accept="video/*,audio/*" required>
<label for="language">Spoken language</label>
<select id="language" name="language"><option value="en">English</option><option value="ru">Русский</option><option value="th">ไทย</option></select>
<label for="api-key">API key <small>(only needed when the server has authentication enabled)</small></label>
<input id="api-key" type="password" autocomplete="off" placeholder="Optional API key">
<button id="submit" type="submit">Upload and analyze</button>
</form>
<div id="status" role="status" aria-live="polite">Ready. The server must be running with a Voxa worker.</div>
<div id="download"></div>
</main>
<script>
const form=document.getElementById("job-form");
const statusBox=document.getElementById("status");
const downloadBox=document.getElementById("download");
const submitButton=document.getElementById("submit");
const keyInput=document.getElementById("api-key");
function headers(){const key=keyInput.value.trim();return key?{"X-API-Key":key}:{};}
function showStatus(message){statusBox.textContent=message;}
async function poll(jobId){
  let consecutiveErrors=0;
  for(;;){
    await new Promise(resolve=>setTimeout(resolve,2000));
    let response;
    try{
      response=await fetch("/v1/jobs/"+encodeURIComponent(jobId),{headers:headers()});
    }catch(error){
      consecutiveErrors++;
      showStatus("Connection interrupted ("+consecutiveErrors+"/5). Retrying automatically…");
      if(consecutiveErrors>=5)throw new Error("Could not reconnect to Voxa after 5 attempts. The job may still be running; its ID is "+jobId+".");
      await new Promise(resolve=>setTimeout(resolve,Math.min(10000,consecutiveErrors*2000)));
      continue;
    }
    if(!response.ok)throw new Error("Could not read job status ("+response.status+"). Check the API key and server.");
    consecutiveErrors=0;
    const job=await response.json();
    const stage=job.metadata?.stage||job.status;
    showStatus("Job: "+job.job_id+"\\nStatus: "+job.status+"\\nStage: "+stage+"\\n"+job.explanation);
    if(job.status==="completed"){
      const link=document.createElement("a");
      link.href="/v1/jobs/"+encodeURIComponent(jobId)+"/evidence/download";
      link.textContent="Download evidence package (JSON)";
      link.addEventListener("click",event=>{
        const key=keyInput.value.trim();
        if(key){
          event.preventDefault();
          fetch(link.href,{headers:headers()}).then(r=>{
            if(!r.ok)throw new Error("Download failed ("+r.status+").");
            return r.blob();
          }).then(blob=>{
            const url=URL.createObjectURL(blob);
            const a=document.createElement("a");a.href=url;a.download="voxa-evidence-"+jobId+".json";a.click();
            setTimeout(()=>URL.revokeObjectURL(url),1000);
          }).catch(error=>showStatus(error.message));
        }
      });
      downloadBox.replaceChildren(link);
      return;
    }
    if(job.status==="failed"){
      showStatus("Processing failed. "+(job.metadata?.error||job.explanation));
      return;
    }
    if(job.status==="awaiting_media_access"){
      showStatus("Voxa cannot access this source automatically. Upload the media file directly to process it. Job: "+jobId);
      return;
    }
    if(!["queued","processing","created"].includes(job.status)){
      throw new Error("Voxa returned an unrecognized job status: "+job.status);
    }
  }
}
form.addEventListener("submit",async event=>{
  event.preventDefault();
  const file=document.getElementById("file").files[0];
  if(!file)return;
  submitButton.disabled=true;downloadBox.replaceChildren();
  showStatus("Uploading "+file.name+" …");
  try{
    const data=new FormData();
    data.append("file",file);data.append("language",document.getElementById("language").value);
    const response=await fetch("/v1/uploads",{method:"POST",headers:headers(),body:data});
    if(!response.ok)throw new Error("Upload failed ("+response.status+"): "+await response.text());
    const job=await response.json();
    showStatus("Upload received. Job: "+job.job_id+"\nWaiting for worker…");
    await poll(job.job_id);
  }catch(error){showStatus(error.message);}
  finally{submitButton.disabled=false;}
});
</script>
</body>
</html>
"""
