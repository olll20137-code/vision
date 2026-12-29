"""Small dependency-free browser interface for local Voxa instances."""

INDEX_HTML = r"""<!doctype html>
<html lang="ru">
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
input[type=password],input[type=text],input[type=url]{width:100%;box-sizing:border-box}.intro{margin-bottom:22px}.hint{display:block;margin:5px 0 12px;line-height:1.4}.key-row{display:flex;gap:8px;align-items:stretch}.key-row input{min-width:0;flex:1}.key-row button{margin:0;white-space:nowrap}.secondary{border:1px solid color-mix(in srgb,CanvasText 25%,transparent);background:transparent}.key-row button:focus-visible,input:focus-visible,select:focus-visible,button:focus-visible{outline:2px solid Highlight;outline-offset:2px}
button{margin-top:18px;cursor:pointer}
#status{white-space:pre-wrap;margin-top:20px;padding:12px;border-radius:8px;background:color-mix(in srgb,CanvasText 7%,Canvas)}
a{display:inline-block;margin-top:12px}
small{opacity:.75}
</style>
</head>
<body>
<main>
<h1>Voxa Vision</h1>
<p class="intro">Здесь можно отправить видео на анализ. Выбери <strong>один</strong> способ: вставь ссылку на видео или прикрепи файл. Одновременно заполнять оба поля не нужно.</p>
<form id="job-form">
<label for="media-url">Ссылка на видео</label>
<input id="media-url" type="url" placeholder="Вставь ссылку, например https://…">
<small class="hint">Используй прямую ссылку на поддерживаемый видеофайл. Ссылки на YouTube и другие платформы могут быть недоступны для автоматической обработки.</small>
<label for="file">Или выбери видеофайл с устройства</label>
<input id="file" name="file" type="file" accept="video/*,audio/*">
<label for="language">Язык речи в видео</label>
<select id="language" name="language"><option value="ru">Русский</option><option value="en">Английский</option><option value="th">Тайский</option></select>
<small class="hint">Выбери язык, на котором говорят в ролике. Это помогает точнее распознать речь.</small>
<label for="api-key">Ключ доступа к Voxa</label>
<div class="key-row"><input id="api-key" type="password" autocomplete="off" spellcheck="false" placeholder="Вставь VOXA_VISION_API_KEY"><button id="toggle-api-key" class="secondary" type="button" aria-controls="api-key" aria-pressed="false">Показать</button></div>
<small class="hint">Вставь значение переменной <strong>VOXA_VISION_API_KEY</strong> из Render → Environment. Не используй VOXA_MCP_API_KEY. Ключ не отправляй в чат и никому не показывай.</small>
<button id="submit" type="submit">Отправить видео на анализ</button>
</form>
<section id="research-session">
<h2>Research session</h2>
<p>Create a session to group several videos while keeping each video's evidence separate.</p>
<label for="session-title">Session title</label>
<input id="session-title" type="text" maxlength="200" value="Voxa research session">
<button id="create-session" type="button">Create research session</button>
<label for="saved-sessions">Saved sessions</label>
<select id="saved-sessions"><option value="">Choose a saved session</option></select>
<button id="load-session" type="button">Open saved session</button>
<label for="rename-session-title">Rename active session</label>
<input id="rename-session-title" type="text" maxlength="200" placeholder="New session title">
<button id="rename-session" type="button" disabled>Rename session</button>
<button id="refresh-sessions" type="button">Refresh saved sessions</button>
<p id="session-state" role="status" aria-live="polite">No active session.</p>
<label for="attach-job-id">Attach an existing job ID</label>
<input id="attach-job-id" type="text" placeholder="Paste a Voxa job ID">
<button id="attach-job" type="button">Add job to session</button>
<button id="refresh-session" type="button" disabled>Refresh session evidence</button>
<button id="compare-session" type="button" disabled>Compare transcripts across clips</button>
<a id="session-download" hidden>Download complete session evidence (JSON)</a>
<div id="session-clips" aria-live="polite"></div>
<pre id="session-evidence" aria-live="polite"></pre>
<pre id="session-clip-detail" aria-live="polite"></pre>
<div id="session-frame-previews" aria-live="polite"></div>
</section>
<div id="status" role="status" aria-live="polite">Ready. The server must be running with a Voxa worker.</div>
<div id="download"></div>
<section id="moment-inspector">
<h2>Inspect a moment</h2>
<p>Enter a completed job ID and a timestamp in seconds to retrieve nearby audio, subtitle, and visual evidence.</p>
<label for="moment-job-id">Job ID</label>
<input id="moment-job-id" type="text" placeholder="Paste a completed Voxa job ID">
<label for="moment-time">Timestamp (seconds)</label>
<input id="moment-time" type="number" min="0" step="0.01" value="0">
<label for="moment-radius">Context radius (seconds, maximum 60)</label>
<input id="moment-radius" type="number" min="0" max="60" step="0.5" value="5">
<button id="inspect-moment" type="button">Inspect this moment</button>
<button id="find-moments" type="button">Find detected moments</button>
<div id="moment-navigation" aria-live="polite"></div>
<button id="load-more-moment" type="button" hidden>Load more evidence</button>
<pre id="moment-result" aria-live="polite"></pre>
</section>
</main>
<script>
const form=document.getElementById("job-form");
const statusBox=document.getElementById("status");
const downloadBox=document.getElementById("download");
const submitButton=document.getElementById("submit");
const keyInput=document.getElementById("api-key");
const toggleApiKeyButton=document.getElementById("toggle-api-key");
toggleApiKeyButton.addEventListener("click",()=>{
  const showing=keyInput.type==="text";
  keyInput.type=showing?"password":"text";
  toggleApiKeyButton.textContent=showing?"Показать":"Скрыть";
  toggleApiKeyButton.setAttribute("aria-pressed",String(!showing));
});
const momentJobInput=document.getElementById("moment-job-id");
const momentTimeInput=document.getElementById("moment-time");
const momentRadiusInput=document.getElementById("moment-radius");
const inspectMomentButton=document.getElementById("inspect-moment");
const momentResult=document.getElementById("moment-result");
let momentOffset=0;
let momentQuery=null;
const loadMoreMomentButton=document.getElementById("load-more-moment");
async function loadMomentEvidence(offset,append){
  const jobId=momentJobInput.value.trim();
  const atText=momentTimeInput.value.trim();
  const radiusText=momentRadiusInput.value.trim();
  const at=Number(atText),radius=Number(radiusText);
  if(!jobId){momentResult.textContent="Enter a completed job ID.";return;}
  if(!atText||!radiusText||!Number.isFinite(at)||at<0||!Number.isFinite(radius)||radius<0||radius>60){
    momentResult.textContent="Timestamp must be non-negative and radius must be between 0 and 60 seconds.";return;
  }
  inspectMomentButton.disabled=true;loadMoreMomentButton.disabled=true;
  if(!append){
    momentQuery={jobId,at,radius};momentOffset=0;
    for(const url of framePreviewUrls)URL.revokeObjectURL(url);
    framePreviewUrls.length=0;momentResult.replaceChildren();
  }
  try{
    const data=await requestJson("/v1/jobs/"+encodeURIComponent(jobId)+"/context?at_seconds="+encodeURIComponent(at)+"&radius_seconds="+encodeURIComponent(radius)+"&offset="+offset+"&limit=500");
    if(!append){
      const summary=document.createElement("p");
      summary.textContent=data.evidence_count+" total evidence record(s) from "+data.range_seconds.start.toFixed(2)+"–"+data.range_seconds.end.toFixed(2)+" seconds.";
      momentResult.append(summary);
    }
    if(data.evidence.length){
      let list=momentResult.querySelector("ol");
      if(!list){list=document.createElement("ol");momentResult.append(list);}
      for(const record of data.evidence){
        const item=document.createElement("li"),content=record.content||{};
        const detail=typeof content.text==="string"?content.text:(typeof content.caption==="string"?content.caption:JSON.stringify(content));
        item.textContent=record.timestamp_seconds.toFixed(2)+"–"+record.end_seconds.toFixed(2)+" s | "+record.modality+" | "+record.evidence_type+" | "+detail;
        list.append(item);
      }
    }else if(!append){
      const empty=document.createElement("p");empty.textContent="No evidence records overlap this time window.";momentResult.append(empty);
    }
    for(const frame of data.source_frames){
      const figure=document.createElement("figure"),img=document.createElement("img"),caption=document.createElement("figcaption");
      img.alt="Source frame "+frame.frame_index+" from "+jobId;img.loading="lazy";img.style.maxWidth="100%";img.style.height="auto";
      caption.textContent="Source frame "+frame.frame_index;figure.append(img,caption);momentResult.append(figure);
      try{
        const response=await fetch(frame.endpoint,{headers:headers()});
        if(!response.ok)throw new Error("Frame unavailable ("+response.status+")");
        const url=URL.createObjectURL(await response.blob());framePreviewUrls.push(url);img.src=url;
      }catch(error){caption.textContent+=" — "+error.message;}
    }
    momentOffset=offset+data.returned_count;
    loadMoreMomentButton.hidden=!data.has_more;
    if(!append){
      const limits=document.createElement("p");limits.textContent=data.interpretation_limit;momentResult.append(limits);
    }
    if(data.has_more)loadMoreMomentButton.textContent="Load more evidence ("+momentOffset+" of "+data.evidence_count+")";
  }catch(error){if(!append)momentResult.textContent=error.message;else{const note=document.createElement("p");note.textContent=error.message;momentResult.append(note);}}
  finally{inspectMomentButton.disabled=false;loadMoreMomentButton.disabled=false;}
}
inspectMomentButton.addEventListener("click",()=>loadMomentEvidence(0,false));
loadMoreMomentButton.addEventListener("click",()=>loadMomentEvidence(momentOffset,true));
const findMomentsButton=document.getElementById("find-moments");
const momentNavigation=document.getElementById("moment-navigation");
findMomentsButton.addEventListener("click",async()=>{
  const jobId=momentJobInput.value.trim();
  if(!jobId){momentNavigation.textContent="Enter a completed job ID.";return;}
  findMomentsButton.disabled=true;momentNavigation.textContent="Finding candidate moments…";
  try{
    const data=await requestJson("/v1/jobs/"+encodeURIComponent(jobId)+"/moments");
    momentNavigation.replaceChildren();
    const heading=document.createElement("p");
    heading.textContent=data.moment_count+" candidate moment window(s) in this clip.";
    momentNavigation.append(heading);
    if(!data.moments.length){
      const empty=document.createElement("p");empty.textContent="No sampled visual changes or candidate scene cuts were detected. You can still inspect any timestamp manually.";momentNavigation.append(empty);
    }
    for(const moment of data.moments){
      const card=document.createElement("section");
      const label=document.createElement("p");
      const start=Number(moment.start_seconds),end=Number(moment.end_seconds);
      label.textContent=start.toFixed(2)+"–"+end.toFixed(2)+" s | "+moment.evidence_count+" evidence record(s) | "+moment.anchor_count+" anchor(s) | captions "+moment.visual_caption_count+" | objects "+moment.object_detection_count+" | speech "+moment.transcript_count+" | subtitles "+moment.subtitle_count;
      const inspect=document.createElement("button");
      inspect.type="button";inspect.textContent="Inspect this region";
      inspect.addEventListener("click",()=>{
        momentTimeInput.value=String(moment.anchors.length?moment.anchors[0].timestamp_seconds:(start+end)/2);
        loadMomentEvidence(0,false);
      });
      card.append(label,inspect);
      if(moment.truncated){
        const warning=document.createElement("p");warning.textContent="Moment list truncated; "+moment.omitted_window_count+" additional window(s) omitted.";card.append(warning);
      }
      momentNavigation.append(card);
    }
    const limits=document.createElement("p");limits.textContent=data.interpretation_limit;momentNavigation.append(limits);
  }catch(error){momentNavigation.textContent=error.message;}
  finally{findMomentsButton.disabled=false;}
});

const sessionTitle=document.getElementById("session-title");
const savedSessions=document.getElementById("saved-sessions");
const loadSessionButton=document.getElementById("load-session");
const refreshSessionsButton=document.getElementById("refresh-sessions");
const renameSessionButton=document.getElementById("rename-session");
const renameSessionTitle=document.getElementById("rename-session-title");
const sessionState=document.getElementById("session-state");
const sessionEvidence=document.getElementById("session-evidence");
const sessionDownload=document.getElementById("session-download");
const createSessionButton=document.getElementById("create-session");
const attachJobButton=document.getElementById("attach-job");
const refreshSessionButton=document.getElementById("refresh-session");
const compareSessionButton=document.getElementById("compare-session");
let activeSessionId=null;
function headers(){const key=keyInput.value.trim();return key?{"X-API-Key":key}:{};}
async function requestJson(url,options={}){
  const response=await fetch(url,{...options,headers:{...headers(),...(options.headers||{})}});
  if(!response.ok)throw new Error("Request failed ("+response.status+"): "+await response.text());
  return response.json();
}
async function loadSavedSessions(){
  const data=await requestJson("/v1/sessions");
  const selected=activeSessionId||savedSessions.value;
  savedSessions.replaceChildren(new Option("Choose a saved session",""));
  for(const session of data.sessions){
    const option=new Option(
      session.title+" — "+session.completed_count+"/"+session.job_count+" complete",
      session.session_id
    );
    savedSessions.add(option);
  }
  if(selected)savedSessions.value=selected;
}
const framePreviewUrls=[];
async function renderComparisonFramePreviews(comparison){
  const container=document.getElementById("session-frame-previews");
  for(const url of framePreviewUrls)URL.revokeObjectURL(url);
  framePreviewUrls.length=0;
  container.replaceChildren();
  const observations=[];
  for(const candidate of [...(comparison.visual_observation_candidates||[]),...(comparison.scene_caption_candidates||[])]){
    for(const observation of candidate.observations||[])observations.push(observation);
  }
  const unique=new Map();
  for(const item of observations)unique.set(item.job_id+":"+item.frame_index,item);
  if(!unique.size)return;
  const allItems=[...unique.values()];
  const items=allItems.slice(0,24);
  const heading=document.createElement("h3");heading.textContent="Source frames for visual comparison";container.append(heading);
  if(allItems.length>items.length){const note=document.createElement("p");note.textContent="Showing "+items.length+" of "+allItems.length+" distinct source frames.";container.append(note);}
  for(const item of items){
    const card=document.createElement("figure");card.style.display="inline-flex";card.style.flexDirection="column";card.style.verticalAlign="top";card.style.maxWidth="260px";card.style.margin="8px";
    const caption=document.createElement("figcaption");
    caption.textContent=item.job_id+" — "+Number(item.timestamp_seconds).toFixed(2)+" s"+(item.caption?" | "+item.caption:"");
    const img=document.createElement("img");img.alt="Source frame from "+item.job_id+" at "+item.timestamp_seconds+" seconds";img.loading="lazy";img.style.maxWidth="240px";img.style.height="auto";
    const note=document.createElement("span");note.textContent="Loading source frame…";
    card.append(img,caption,note);
    const context=item.temporal_context||[];
    if(context.length){
      const details=document.createElement("details");
      const summary=document.createElement("summary");summary.textContent="Nearby audio and subtitle context ("+context.length+")";
      const contextList=document.createElement("ul");
      for(const record of context){
        const entry=document.createElement("li");
        const content=record.content||{};
        const value=typeof content.text==="string"?content.text:(content.speaker_id?"Speaker "+content.speaker_id:JSON.stringify(content));
        const delta=Number(record.timestamp_delta_seconds||0);
        entry.textContent=record.evidence_type+" — "+(delta>0?"+":"")+delta.toFixed(2)+" s: "+value;
        contextList.append(entry);
      }
      details.append(summary,contextList);
      if(item.temporal_context_truncated){const more=document.createElement("p");more.textContent="Additional nearby records were omitted.";details.append(more);}
      card.append(details);
    }else{
      const empty=document.createElement("span");empty.textContent="No nearby audio or subtitle evidence.";card.append(empty);
    }
    container.append(card);
    try{
      const response=await fetch("/v1/jobs/"+encodeURIComponent(item.job_id)+"/frames/"+encodeURIComponent(item.frame_index),{headers:headers()});
      if(!response.ok)throw new Error("Frame unavailable ("+response.status+")");
      const url=URL.createObjectURL(await response.blob());framePreviewUrls.push(url);img.src=url;note.textContent="Source frame "+item.frame_index;
    }catch(error){note.textContent=error.message;}
  }
}
function renderSessionJobs(data){
  const container=document.getElementById("session-clips");
  container.replaceChildren();
  const jobs=[
    ...data.clips.map(clip=>({job_id:clip.job_id,status:"completed"})),
    ...data.pending_jobs
  ];
  if(!jobs.length){
    const empty=document.createElement("p");empty.textContent="No videos attached to this session.";container.append(empty);return;
  }
  for(const job of jobs){
    const row=document.createElement("div");
    row.style.display="flex";row.style.alignItems="center";row.style.gap="12px";row.style.flexWrap="wrap";
    const label=document.createElement("span");
    label.textContent=job.job_id+" — "+job.status;
    const remove=document.createElement("button");
    remove.type="button";remove.textContent="Remove from session";remove.style.marginTop="8px";
    remove.addEventListener("click",async()=>{
      remove.disabled=true;
      try{
        await requestJson("/v1/sessions/"+encodeURIComponent(activeSessionId)+"/jobs/"+encodeURIComponent(job.job_id),{method:"DELETE"});
        await refreshSession();
        await loadSavedSessions();
      }catch(error){sessionState.textContent=error.message;remove.disabled=false;}
    });
    row.append(label);
    if(job.status==="completed"){
      const view=document.createElement("button");
      view.type="button";view.textContent="View this clip's evidence";view.style.marginTop="8px";
      view.addEventListener("click",async()=>{
        view.disabled=true;
        try{
          const detail=await requestJson("/v1/sessions/"+encodeURIComponent(activeSessionId)+"/jobs/"+encodeURIComponent(job.job_id)+"/evidence");
          document.getElementById("session-clip-detail").textContent=JSON.stringify(detail,null,2);
        }catch(error){sessionState.textContent=error.message;}
        finally{view.disabled=false;}
      });
      row.append(view);
    }
    row.append(remove);container.append(row);
  }
}
async function refreshSession(){
  if(!activeSessionId)return;
  const data=await requestJson("/v1/sessions/"+encodeURIComponent(activeSessionId)+"/evidence");
  sessionEvidence.textContent=JSON.stringify(data,null,2);
  renderSessionJobs(data);
  sessionState.textContent="Session: "+data.session.title+" | "+data.clip_count+" completed clip(s) | "+data.pending_jobs.length+" pending job(s).";
  sessionDownload.hidden=false;
  sessionDownload.href="/v1/sessions/"+encodeURIComponent(activeSessionId)+"/evidence/download";
  sessionDownload.onclick=event=>{
    const key=keyInput.value.trim();
    if(!key)return;
    event.preventDefault();
    fetch(sessionDownload.href,{headers:headers()}).then(response=>{
      if(!response.ok)throw new Error("Session download failed ("+response.status+").");
      return response.blob();
    }).then(blob=>{
      const url=URL.createObjectURL(blob);
      const link=document.createElement("a");link.href=url;link.download="voxa-session-"+activeSessionId+".json";link.click();
      setTimeout(()=>URL.revokeObjectURL(url),1000);
    }).catch(error=>{sessionState.textContent=error.message;});
  };
}
function showStatus(message){statusBox.textContent=message;}
function uploadFile(file,language){
  return new Promise((resolve,reject)=>{
    const xhr=new XMLHttpRequest();
    xhr.open("POST","/v1/uploads");
    const key=keyInput.value.trim();
    if(key)xhr.setRequestHeader("X-API-Key",key);
    xhr.upload.addEventListener("progress",event=>{
      if(event.lengthComputable){
        const percent=Math.round(event.loaded/event.total*100);
        const loaded=(event.loaded/1024/1024).toFixed(1);
        const total=(event.total/1024/1024).toFixed(1);
        showStatus("Uploading "+file.name+" — "+percent+"% ("+loaded+" of "+total+" MB)\nDo not close this page until the upload finishes.");
      }else{
        showStatus("Uploading "+file.name+" — "+(event.loaded/1024/1024).toFixed(1)+" MB sent…");
      }
    });
    xhr.addEventListener("load",()=>{
      let data;
      try{data=JSON.parse(xhr.responseText||"{}");}
      catch{reject(new Error("Voxa returned an unreadable upload response (HTTP "+xhr.status+")."));return;}
      if(xhr.status<200||xhr.status>=300){
        reject(new Error("Upload failed ("+xhr.status+"): "+(data.detail||xhr.responseText||"Unknown server error")));
        return;
      }
      resolve(data);
    });
    xhr.addEventListener("error",()=>reject(new Error("The upload connection was interrupted. Check the network and try again.")));
    xhr.addEventListener("abort",()=>reject(new Error("The upload was cancelled.")));
    xhr.addEventListener("timeout",()=>reject(new Error("The upload timed out. Try a smaller file or a more stable connection.")));
    const data=new FormData();
    data.append("file",file);data.append("language",language);
    xhr.send(data);
  });
}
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
  const mediaUrl=document.getElementById("media-url").value.trim();
  const language=document.getElementById("language").value;
  if(Boolean(file)===Boolean(mediaUrl)){
    showStatus("Choose either one media file or one video URL.");
    return;
  }
  submitButton.disabled=true;downloadBox.replaceChildren();
  try{
    let job;
    if(file){
      showStatus("Preparing upload of "+file.name+"…");
      job=await uploadFile(file,language);
    }else{
      showStatus("Submitting video URL …");
      const response=await fetch("/v1/jobs",{method:"POST",headers:{...headers(),"Content-Type":"application/json"},body:JSON.stringify({url:mediaUrl,language})});
      if(!response.ok)throw new Error("Job submission failed ("+response.status+"): "+await response.text());
      job=await response.json();
    }
    if(activeSessionId){
      await requestJson("/v1/sessions/"+encodeURIComponent(activeSessionId)+"/jobs/"+encodeURIComponent(job.job_id),{method:"POST"});
      sessionState.textContent="Job "+job.job_id+" added to the active session.";
      await refreshSession();
    }
    showStatus("Job submitted. Job: "+job.job_id+"\nWaiting for worker or source-access assessment…");
    await poll(job.job_id);
    if(activeSessionId)await refreshSession();
  }catch(error){showStatus(error.message);}
  finally{submitButton.disabled=false;}
});
createSessionButton.addEventListener("click",async()=>{
  createSessionButton.disabled=true;
  try{
    const data=await requestJson("/v1/sessions",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({title:sessionTitle.value})});
    activeSessionId=data.session_id;
    renameSessionTitle.value=data.title;
    renameSessionButton.disabled=false;
    sessionState.textContent="Active session: "+data.title+" ("+activeSessionId+")";
    refreshSessionButton.disabled=false;
    compareSessionButton.disabled=false;
    sessionEvidence.textContent="";
    await loadSavedSessions();
  }catch(error){sessionState.textContent=error.message;}
  finally{createSessionButton.disabled=false;}
});
loadSessionButton.addEventListener("click",async()=>{
  const sessionId=savedSessions.value;
  if(!sessionId){sessionState.textContent="Choose a saved session first.";return;}
  activeSessionId=sessionId;
  renameSessionTitle.value=savedSessions.options[savedSessions.selectedIndex].text.split(" — ")[0];
  renameSessionButton.disabled=false;
  refreshSessionButton.disabled=false;
  compareSessionButton.disabled=false;
  try{await refreshSession();}
  catch(error){sessionState.textContent=error.message;}
});
refreshSessionsButton.addEventListener("click",async()=>{
  refreshSessionsButton.disabled=true;
  try{await loadSavedSessions();}
  catch(error){sessionState.textContent=error.message;}
  finally{refreshSessionsButton.disabled=false;}
});
renameSessionButton.addEventListener("click",async()=>{
  if(!activeSessionId){sessionState.textContent="Open a session first.";return;}
  renameSessionButton.disabled=true;
  try{
    const data=await requestJson("/v1/sessions/"+encodeURIComponent(activeSessionId),{
      method:"PATCH",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({title:renameSessionTitle.value})
    });
    sessionState.textContent="Session renamed: "+data.title;
    await loadSavedSessions();
  }catch(error){sessionState.textContent=error.message;}
  finally{renameSessionButton.disabled=false;}
});
attachJobButton.addEventListener("click",async()=>{
  if(!activeSessionId){sessionState.textContent="Create a session first.";return;}
  const jobId=document.getElementById("attach-job-id").value.trim();
  if(!jobId){sessionState.textContent="Enter an existing job ID.";return;}
  attachJobButton.disabled=true;
  try{
    await requestJson("/v1/sessions/"+encodeURIComponent(activeSessionId)+"/jobs/"+encodeURIComponent(jobId),{method:"POST"});
    document.getElementById("attach-job-id").value="";
    await refreshSession();
  }catch(error){sessionState.textContent=error.message;}
  finally{attachJobButton.disabled=false;}
});
sessionState.textContent="Вставь API-ключ выше. Сохранённые сессии загрузятся после ввода ключа.";
keyInput.addEventListener("change",async()=>{
  if(!keyInput.value.trim()){
    sessionState.textContent="Ключ очищен. Введи API-ключ, чтобы загрузить сохранённые сессии.";
    return;
  }
  refreshSessionsButton.disabled=true;
  sessionState.textContent="Проверяю ключ и загружаю сохранённые сессии…";
  try{
    await loadSavedSessions();
    sessionState.textContent="Ключ принят. Сохранённые сессии обновлены.";
  }catch(error){
    sessionState.textContent=error.message;
  }finally{
    refreshSessionsButton.disabled=false;
  }
});
compareSessionButton.addEventListener("click",async()=>{
  if(!activeSessionId)return;
  compareSessionButton.disabled=true;
  try{
    const comparison=await requestJson("/v1/sessions/"+encodeURIComponent(activeSessionId)+"/comparison");
    document.getElementById("session-clip-detail").textContent=JSON.stringify(comparison,null,2);
    await renderComparisonFramePreviews(comparison);
    sessionState.textContent="Comparison ready: "+comparison.clip_count+" completed clip(s), "+comparison.repeated_exact_phrases.length+" repeated exact phrase(s), "+comparison.context_overlap_candidates.length+" text context candidate(s), "+comparison.visual_candidate_count+" visual category candidate(s), "+comparison.scene_caption_candidate_count+" scene caption candidate(s), "+comparison.pending_jobs.length+" pending job(s).";
  }catch(error){sessionState.textContent=error.message;}
  finally{compareSessionButton.disabled=false;}
});
refreshSessionButton.addEventListener("click",async()=>{
  refreshSessionButton.disabled=true;
  try{await refreshSession();}catch(error){sessionState.textContent=error.message;}
  finally{refreshSessionButton.disabled=false;}
});
</script>
</body>
</html>
"""
