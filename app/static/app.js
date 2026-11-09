const file=document.getElementById("file"),button=document.getElementById("analyze"),status=document.getElementById("status");
button.onclick=async()=>{if(!file.files.length){status.textContent="Choose a file first.";return}
const form=new FormData();form.append("file",file.files[0]);button.disabled=true;status.textContent="Processing…";
try{const response=await fetch("/api/analyze",{method:"POST",body:form});const data=await response.json();if(!response.ok)throw Error(data.detail||"Processing failed");
document.getElementById("empty").classList.add("hidden");
document.getElementById("regions").textContent=data.kind==="image"?data.details.crack_regions:data.details.max_regions_in_frame;
document.getElementById("frames").textContent=data.details.frames??"1";
document.getElementById("duration").textContent=data.details.duration_seconds?data.details.duration_seconds+" s":"—";
const img=document.getElementById("resultImage"),vid=document.getElementById("resultVideo");img.classList.add("hidden");vid.classList.add("hidden");
if(data.kind==="image"){img.src=data.result_url;img.classList.remove("hidden")}else{vid.src=data.result_url;vid.classList.remove("hidden")}
status.textContent="Analysis complete.";
}catch(error){status.textContent=error.message}finally{button.disabled=false}};
