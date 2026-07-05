(function(){'use strict';function initGroupLinks(){var groups=document.querySelectorAll('.is-cocoon-group-link');groups.forEach(function(group){var url=group.getAttribute('data-cocoon-group-link');var newTab=group.getAttribute('data-cocoon-group-link-target')==='_blank';if(!url){return;}
var navigate=function(){var sanitized=url.replace(/[\u0000-\u001F\u007F-\u009F\s]+/g,'').toLowerCase();if(sanitized.indexOf('javascript:')===0||sanitized.indexOf('vbscript:')===0||sanitized.indexOf('data:')===0){return;}
if(newTab){window.open(url,'_blank','noopener,noreferrer');}else{window.location.href=url;}};group.addEventListener('click',function(e){var selection=window.getSelection();if(selection&&selection.toString().length>0){return;}
var clickedGroupLink=e.target.closest('.is-cocoon-group-link');if(clickedGroupLink&&clickedGroupLink!==group){return;}
var interactiveSelectors='a, button, input, textarea, select, details, summary, video, audio, [role="button"]';var clickedEl=e.target.closest(interactiveSelectors);if(clickedEl&&group.contains(clickedEl)&&clickedEl!==group){return;}
if(e.ctrlKey||e.metaKey||e.shiftKey){e.preventDefault();var wasNewTab=newTab;newTab=true;navigate();newTab=wasNewTab;return;}
e.preventDefault();navigate();});});}
if(document.readyState==='loading'){document.addEventListener('DOMContentLoaded',initGroupLinks);}else{initGroupLinks();}})();