'use strict';
const $ = id => document.getElementById(id);
const token = document.querySelector('meta[name="csrf-token"]').content;
const names = {status:'设备状态',check:'识别链路检查',camera:'拍摄并识别',grab_preview:'抓取流程预览',place_preview:'放置流程预览',grab:'实际抓取',place:'实际放置',enable:'使能机械臂',can_reset:'重置 CAN',home:'机械臂回零点'};
const states = {queued:'准备中',running:'运行中',awaiting_confirmation:'等待确认',completed:'任务结束',failed:'任务失败',cancelled:'已取消',interrupted:'状态待核对'};
const phases = {sam3_ready:'识别模型就绪检查',rgbd_capture:'采集同步 RGB-D',sam3_segment:'SAM3 分割',arm_before:'读取观察前反馈',arm_after:'核对观察后反馈',save_raw:'保存原始观测',save_observation:'保存识别观测',table_support_candidates:'筛选桌面支撑区',model_load:'加载运动学模型',collision_model_load:'加载碰撞模型',place_ik:'放置逆解',place_collision_checks:'放置碰撞检查',grasp_geometry:'计算抓取几何',grasp_ik:'抓取逆解',grasp_collision_checks:'抓取碰撞检查'};
Object.assign(phases,{plan_remote:'本机规划',move_home:'执行：回零位',move_raise:'执行：先抬臂',move_turn_j1:'执行：转到观察侧',move_untwist_j1:'执行：J1 归正',move_grasp:'执行：接近目标',move_retract:'执行：返回观察位',move_release_point:'执行：到释放位',move_place_observation:'执行：到放置观察位',move_observation:'执行：回到观察位'});
let state = null, view = 'overlay', dispatching = false, lastLogs = '', toastTimer;
const clock = new Intl.DateTimeFormat('zh-CN',{timeZone:'America/Los_Angeles',hour:'2-digit',minute:'2-digit',second:'2-digit',hour12:false});
const timeText = seconds => clock.format(new Date(seconds * 1000));
function toast(text){$('toast').textContent=text;$('toast').hidden=false;clearTimeout(toastTimer);toastTimer=setTimeout(()=>{$('toast').hidden=true},4500)}
async function post(path,body){const r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json','X-CSRF-Token':token},body:JSON.stringify(body)});const s=await r.json();if(!r.ok)throw Error(s.error||'请求失败');return s}
function friendly(error){if(/PC planner unreachable|SAM3 request failed/.test(error))return '本机识别或规划服务未就绪。点击“启动 SAM3 服务”，就绪后重试。';if(/no feasible grasp/.test(error))return '所有候选抓取都未通过检查，详见日志中的拒绝原因。可挪动物体后重试。';if(/no confident target/.test(error))return '没有识别到明确目标。检查目标名称、视野和光照后，重新拍摄。';if(/unambiguous target|multiple targets/.test(error))return '画面中有多个匹配目标。请使用更具体的名称，或只保留一个目标。';if(/synchronization timeout/.test(error))return 'RGB-D 未在时限内同步。检查相机连接后重新拍摄。';if(/No device connected|No device found/.test(error))return '未检测到相机。检查 smalldog 上的 USB 3 数据连接和供电。';return error}
function render(){if(!state)return;const job=state.current, busy=state.busy||dispatching, edge=state.status;const stamp=edge?.received_at||edge?.checked_at;const fresh=stamp&&Date.now()/1000-stamp<600;
 for(const [key,label] of [['local','本机'],['remote','远端']]){const s=state.storage?.[key];$('storage-'+key).textContent=s?`${label} ${(s.bytes/1048576).toFixed(1)} / ${s.max_bytes/1048576} MiB · ${s.jobs} 个任务${s.over_limit?' · 受保护数据超限':''}`:`${label}用量尚未返回`}
 const policy=state.storage?.local;if(policy)$('storage-policy').textContent=`最多 ${policy.max_jobs} 个任务 / ${policy.max_age_s/86400} 天；任务前后自动清理。保护当前任务与最新抓取记录。`;
 const visualization=state.visualization;if(visualization){$('trajectory-title').textContent=visualization.title;$('trajectory-notice').textContent=visualization.notice;$('trajectory-source').textContent={workflow:'流程参考',historical:'历史规划',current:'本轮任务'}[visualization.source]||visualization.source;$('trajectory-source').className='tag '+visualization.source}
 document.querySelectorAll('[data-replay]').forEach(button=>{button.disabled=busy});
 $('workflow-progress').textContent=job?`${names[job.action]||job.action} / ${states[job.state]||job.state}${job.phase?' / '+(phases[job.phase]||job.phase):''}`:'当前没有正在执行的流程。';
 $('busy-tag').textContent=busy?'任务占用':'空闲';$('busy-tag').className='tag'+(busy?' busy':'');
 $('camera-status').textContent=edge?(edge.cameras?.length?edge.cameras.map(c=>`${c.name.replace('RealSense ','')} / USB ${c.usb}`).join(', '):'未检测到'): '尚未查询';
 $('arm-status').textContent=edge?(edge.arm?.ready?'反馈正常 / 已使能':edge.can?.present?(edge.arm?.reason||'等待反馈'):`${edge.can?.channel||'CAN'} 未接入`):'尚未查询';
 $('arm-status').style.color=edge?.arm?.ready?'var(--green)':edge?'var(--amber)':'';
 $('status-time').textContent=stamp?`上次检测 ${timeText(stamp)}${fresh?'':' · 请刷新'}`:'设备状态需手动刷新';
 const services=state.services||{},all=[services.sam3,services.planner],ready=all.every(s=>s==='running'),starting=all.includes('starting'),failed=all.includes('failed');
 $('sam-status').textContent=ready?'已就绪':failed?`启动失败：${services.sam3_error||services.planner_error||'查看日志'}`:starting?'加载中…':'未启动';
 $('sam-status').style.color=ready?'var(--green)':state.services?'var(--amber)':'';
 $('start-services').disabled=ready||starting;$('start-services').textContent=ready?'SAM3 服务已就绪':starting?'正在启动服务…':'启动 SAM3 服务';
 $('can-reset').textContent=`重置 ${edge?.can?.channel||'CAN'}`;
 document.querySelectorAll('[data-action]').forEach(button=>{const action=button.dataset.action,moving=['grab','place'].includes(action),armed=['enable','home'].includes(action),acknowledged=$('acknowledge').checked;button.disabled=busy||(moving&&(!edge?.arm?.ready||!fresh||!acknowledged))||(armed&&(!edge?.can?.up||!acknowledged))});
 $('execution-reason').textContent=!edge?'先刷新设备状态，确认机械臂已就绪。':!edge.arm?.ready?`机械臂未就绪：${edge.arm?.reason||'检查 CAN 和反馈'}`:!fresh?'设备状态已过期，请刷新。':!$('acknowledge').checked?'确认现场条件后，可下发实际动作。':'下发前仍会重新读取实际反馈。';
 if(!job)return;
 $('task-title').textContent=names[job.action]||job.action;$('task-subtitle').textContent=`${job.name?`目标：${job.name}　` : ''}${timeText(job.started_at)} 开始${job.empty_run?'　空爪演练':''}`;
 $('task-state').textContent=states[job.state]||job.state;$('task-state').className='state-label '+job.state;
 $('error-banner').hidden=!job.error;$('error-banner').textContent=friendly(job.error||'');
 const waiting=job.state==='awaiting_confirmation';$('confirmation').hidden=!waiting;
 if(waiting){const c=job.confirmation,seconds=Math.max(0,Math.floor(c.expires_at-Date.now()/1000));$('confirm-detail').textContent=`桌面 z=${Number(c.table_height).toFixed(3)} m，TCP [${(c.point||[]).map(x=>Number(x).toFixed(3)).join(', ')}] m，倾角 ${Number(c.tilt_degrees).toFixed(0)}°；观测剩余约 ${seconds} 秒。`;$('confirm-place').disabled=seconds<=0}
 const result=job.result||{};$('metric-score').textContent=Number.isFinite(result.score)?`${(result.score*100).toFixed(1)}%`:'—';$('metric-mask').textContent=Number.isFinite(result.mask_pixels)?result.mask_pixels.toLocaleString():'—';$('metric-latency').textContent=Number.isFinite(result.total_s)?`${result.total_s.toFixed(3)} s`:'—';$('metric-phase').textContent=waiting?'等待 PLACE':phases[job.phase]||states[job.state]||'—';
 renderImage(job);renderLogs(job);
 $('history').replaceChildren();(state.history||[]).slice(0,6).forEach(j=>{const row=document.createElement('div');row.className='history-row';const date=document.createElement('time');date.textContent=timeText(j.started_at);const label=document.createElement('span');label.textContent=(names[j.action]||j.action)+(j.name?` / ${j.name}`:'');const status=document.createElement('span');status.textContent=states[j.state]||j.state;row.append(date,label,status);$('history').append(row)});
}
function renderImage(job){const images=job.images||{},placing=job.action==='place';const fallback=view==='overlay'&&!images.overlay;const source=fallback?images.rgb:images[view];$('frame').hidden=!source;$('empty-view').hidden=!!source;if(source&&$('frame').getAttribute('src')!==source)$('frame').src=source;
 const labels={overlay:placing?'有效深度区域':'分割叠加',rgb:'RGB 原图',mask:placing?'有效深度掩码':'二值掩码',depth:'深度 · 近蓝远红 / 黑色无效'};$('image-label').textContent=fallback?'RGB · 叠加图尚未返回':labels[view];$('image-time').textContent=`本次任务快照 / ${timeText(job.started_at)}`;$('snapshot-note').textContent=source?'与当前任务对应':'当前任务尚无对应图像';
 document.querySelector('[data-view="overlay"]').textContent=labels.overlay;document.querySelector('[data-view="mask"]').textContent=placing?'有效深度':'掩码';$('place-image-note').hidden=!placing;
 document.querySelectorAll('[data-view]').forEach(b=>b.classList.toggle('selected',b.dataset.view===view));
}
function renderLogs(job){const rows=(job.logs||[]).filter(l=>!l.text.startsWith('OPENCLAW_EVENT '));const signature=job.id+':'+rows.length+':'+rows.at(-1)?.time;if(signature===lastLogs)return;lastLogs=signature;const box=$('logs'),atBottom=box.scrollHeight-box.scrollTop-box.clientHeight<60;box.replaceChildren();rows.forEach(entry=>{const row=document.createElement('div');row.className='log-row '+entry.level;const t=document.createElement('time');t.textContent=timeText(entry.time);row.append(t,document.createTextNode(entry.text));box.append(row)});if(atBottom||rows.length<5)box.scrollTop=box.scrollHeight;$('log-action').textContent=names[job.action]||job.action;$('log-count').textContent=`${rows.length} 条`}
async function refresh(){try{const r=await fetch('/api/state',{cache:'no-store'});if(r.status===401){location.reload();return}if(!r.ok)throw Error('控制台连接中断');state=await r.json();$('connection').textContent=`已连接 ${state.host}`;$('connection-dot').className='dot live';render()}catch(e){$('connection').textContent='控制台连接中断';$('connection-dot').className='dot offline';document.querySelectorAll('[data-action]').forEach(b=>b.disabled=true)}}
async function start(action){if(dispatching)return;dispatching=true;render();try{await post('/api/jobs',{action,name:$('object').value,acknowledge:$('acknowledge').checked,empty_run:action.startsWith('place')&&$('empty-run').checked});await refresh()}catch(e){toast(e.message)}finally{dispatching=false;render()}}
document.querySelectorAll('[data-action]').forEach(b=>b.addEventListener('click',()=>start(b.dataset.action)));
document.querySelectorAll('[data-replay]').forEach(b=>b.addEventListener('click',async()=>{try{await post('/api/replay',{action:b.dataset.replay});await refresh()}catch(e){toast(e.message)}}));
document.querySelectorAll('[data-view]').forEach(b=>b.addEventListener('click',()=>{view=b.dataset.view;if(state?.current)renderImage(state.current)}));
$('acknowledge').addEventListener('change',render);$('object').addEventListener('keydown',e=>{if(e.key==='Enter'&&!state?.busy)start('camera')});
for(const [id,decision] of [['confirm-place','PLACE'],['cancel-place','CANCEL']])$(id).addEventListener('click',async()=>{try{await post('/api/confirm',{job_id:state.current.id,decision});await refresh()}catch(e){toast(e.message)}});
$('start-services').addEventListener('click',async()=>{try{await post('/api/services',{});await refresh()}catch(e){toast(e.message)}});
$('copy-log').addEventListener('click',async()=>{try{await navigator.clipboard.writeText((state?.current?.logs||[]).map(l=>`${timeText(l.time)} ${l.text}`).join('\n'));toast('日志已复制')}catch(e){toast('复制失败，可在日志区域选择文本复制')}});
$('frame').addEventListener('error',()=>{$('frame').hidden=true;$('empty-view').hidden=false});
setInterval(()=>{$('clock').textContent=clock.format(new Date())},1000);setInterval(refresh,1000);refresh();
