/* ANHI participant account interface. Loaded after the main dashboard script. */
function currentANHIParticipantToken() {
  return sessionStorage.getItem('anhi_participant_account_token') || '';
}
function openANHIRegistryRegistration() {
  if (!SESSION.researcher && !SESSION.admin) { openLoginModal('researcher'); return; }
  if (!navigator.onLine) { toast('Connect to the internet before registering an ANHI participant.'); return; }
  document.getElementById('modal-anhi-registry')?.classList.add('open');
}
function openParticipantAuthModal() {
  document.getElementById('modal-participant-auth')?.classList.add('open');
  setParticipantAuthTab('login');
}
function setParticipantAuthTab(tab) {
  const login = tab === 'login';
  const activate = tab === 'activate';
  document.getElementById('anhi-participant-login-fields').style.display = login ? 'block' : 'none';
  document.getElementById('anhi-participant-activate-fields').style.display = activate ? 'block' : 'none';
  document.getElementById('anhi-participant-register-fields').style.display = (!login && !activate) ? 'block' : 'none';
  document.getElementById('anhi-auth-login-tab').classList.toggle('active', login);
  document.getElementById('anhi-auth-activate-tab').classList.toggle('active', activate);
  document.getElementById('anhi-auth-register-tab').classList.toggle('active', !login && !activate);
  document.getElementById('anhi-participant-auth-status').textContent = '';
}
async function handleANHIParticipantRecoveryRequest() {
  const email = (document.getElementById('anhi-recovery-email')?.value || '').trim();
  const status = document.getElementById('anhi-participant-auth-status');
  const button = document.getElementById('anhi-recovery-request');
  if (!email) { status.textContent = 'Enter the verified email address linked to your account.'; return; }
  button.disabled = true; button.textContent = 'Sending…';
  try {
    const response = await fetch(API_BASE + '/participants/recovery/request', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email })
    });
    const result = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(result.detail || 'Recovery request could not be processed.');
    status.textContent = result.message || 'If the email is verified, a recovery code will be sent.';
  } catch (error) { status.textContent = error.message || 'Recovery request failed.'; }
  finally { button.disabled = false; button.textContent = 'Send recovery code'; }
}
async function handleANHIParticipantRecoveryConfirm() {
  const email = (document.getElementById('anhi-recovery-email')?.value || '').trim();
  const recovery_code = (document.getElementById('anhi-recovery-code')?.value || '').trim();
  const new_password = document.getElementById('anhi-recovery-password')?.value || '';
  const status = document.getElementById('anhi-participant-auth-status');
  const button = document.getElementById('anhi-recovery-confirm');
  if (new_password.length < 12) { status.textContent = 'Choose a new password of at least 12 characters.'; return; }
  button.disabled = true; button.textContent = 'Resetting…';
  try {
    const response = await fetch(API_BASE + '/participants/recovery/confirm', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email, recovery_code, new_password })
    });
    const result = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(result.detail || 'Password reset failed.');
    status.textContent = result.message || 'Password changed. Sign in with your ANHI Participant ID and new password.';
    document.getElementById('anhi-login-code').focus();
  } catch (error) { status.textContent = error.message || 'Password reset failed.'; }
  finally { button.disabled = false; button.textContent = 'Reset password'; }
}
async function handleANHISelfRegistrationRequest() {
  const email = (document.getElementById('anhi-self-email')?.value || '').trim();
  const requested_pathways = [];
  if (document.getElementById('anhi-self-stroke')?.checked) requested_pathways.push('stroke');
  if (document.getElementById('anhi-self-cognitive')?.checked) requested_pathways.push('cognitive');
  const status = document.getElementById('anhi-self-result');
  const button = document.getElementById('anhi-self-request');
  if (!email || !/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(email)) { status.textContent = 'Enter a valid email address.'; return; }
  if (!requested_pathways.length) { status.textContent = 'Select at least one pathway of interest.'; return; }
  button.disabled = true; button.textContent = 'Sending…';
  try {
    const response = await fetch(API_BASE + '/participants/register/self', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email, requested_pathways })
    });
    const result = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(result.detail || 'Verification request could not be sent.');
    status.textContent = result.message || 'Check your email for the verification code.';
  } catch (error) { status.textContent = error.message || 'Registration request failed.'; }
  finally { button.disabled = false; button.textContent = 'Send email verification code'; }
}
async function handleANHISelfRegistrationVerify() {
  const email = (document.getElementById('anhi-self-email')?.value || '').trim();
  const verification_code = (document.getElementById('anhi-self-code')?.value || '').trim();
  const status = document.getElementById('anhi-self-result');
  const button = document.getElementById('anhi-self-verify');
  if (!/^\d{6}$/.test(verification_code)) { status.textContent = 'Enter the six-digit code sent to your email.'; return; }
  button.disabled = true; button.textContent = 'Verifying…';
  try {
    const response = await fetch(API_BASE + '/participants/register/self/verify', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email, verification_code })
    });
    const result = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(result.detail || 'Email verification failed.');
    if (!result.registered) { status.textContent = result.message || 'An account may already exist. Sign in or use recovery.'; return; }
    status.replaceChildren();
    const id = document.createElement('strong');
    id.textContent = 'Your ANHI Participant ID: ' + result.participant_code;
    id.style.display = 'block'; status.appendChild(id);
    const code = document.createElement('strong');
    code.textContent = 'Your one-time activation code: ' + result.activation_code;
    code.style.display = 'block'; code.style.marginTop = '.4rem'; status.appendChild(code);
    const note = document.createElement('p');
    note.textContent = 'Save these now. The activation code is shown only once and expires. Registration is not research consent; a researcher must separately verify approved consent and enrol your chosen pathway.';
    note.style.marginTop = '.55rem'; status.appendChild(note);
    document.getElementById('anhi-activate-code').value = result.participant_code;
    document.getElementById('anhi-activation-code').value = result.activation_code;
    setParticipantAuthTab('activate');
    document.getElementById('anhi-participant-auth-status').textContent = 'Email verified. Create your private password to activate your account.';
  } catch (error) { status.textContent = error.message || 'Email verification failed.'; }
  finally { button.disabled = false; button.textContent = 'Verify email and create account'; }
}
async function handleANHIRegistryRegister() {
  const ageText = (document.getElementById('anhi-reg-age')?.value || '').trim();
  const age = ageText ? Number(ageText) : null;
  const sex = document.getElementById('anhi-reg-sex')?.value || null;
  const existing = (document.getElementById('anhi-reg-existing')?.value || '').trim();
  const legacy = (document.getElementById('anhi-reg-legacy')?.value || '').trim();
  const site = (document.getElementById('anhi-reg-site')?.value || '').trim() || null;
  const pathways = [];
  if (document.getElementById('anhi-reg-stroke')?.checked) pathways.push('stroke');
  if (document.getElementById('anhi-reg-cognitive')?.checked) pathways.push('cognitive');
  const status = document.getElementById('anhi-reg-status');
  const button = document.getElementById('anhi-reg-submit');
  if (!AUTH_TOKEN) { status.textContent = 'Researcher login is required.'; return; }
  if (!document.getElementById('anhi-reg-duplicate-check')?.checked) { status.textContent = 'Complete the duplicate check before continuing.'; return; }
  if (existing && legacy) { status.textContent = 'Enter an existing ANHI ID or a legacy research ID, not both.'; return; }
  if (age !== null && (!Number.isInteger(age) || age < 1 || age > 120)) { status.textContent = 'Enter a valid age or leave it blank.'; return; }
  if (!pathways.length) { status.textContent = 'Select at least one requested pathway.'; return; }
  if (site && !/^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(site)) { status.textContent = 'The study site must be a registered site UUID.'; return; }
  const paperConsentVerified = !!document.getElementById('anhi-reg-paper-consent')?.checked;
  const followUpPermission = !!document.getElementById('anhi-reg-followup-consent')?.checked;
  const consentVersion = (document.getElementById('anhi-reg-consent-version')?.value || '').trim();
  const consentDate = (document.getElementById('anhi-reg-consent-date')?.value || '').trim();
  const requestedFollowupDate = (document.getElementById('anhi-reg-followup-date')?.value || '').trim();
  if (paperConsentVerified && (!consentVersion || !consentDate)) { status.textContent = 'Enter the approved consent version and paper consent date, or leave the paper-consent verification box unticked.'; return; }
  if (requestedFollowupDate && !followUpPermission) { status.textContent = 'A follow-up date can only be scheduled when the participant has separately agreed to future follow-up.'; return; }
  button.disabled = true; button.textContent = 'Creating account…';
  status.textContent = 'Checking the participant registry…';
  try {
    const response = await fetch(API_BASE + '/research/participants/accounts', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Authorization': 'Bearer ' + AUTH_TOKEN },
      body: JSON.stringify({
        age, sex, site_id: site,
        existing_participant_code: existing || null,
        legacy_research_id: legacy || null,
        duplicate_check_completed: true,
        requested_pathways: pathways
      })
    });
    const result = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(result.detail || 'Participant account could not be created.');
    status.replaceChildren();
    const note = document.createElement('p');
    note.textContent = result.message || 'Participant account created. Hand over the credentials privately.';
    status.appendChild(note);
    if (result.existing_account) {
      const existingNote = document.createElement('strong');
      existingNote.textContent = 'Existing ID: ' + result.participant_code + ' · Status: ' + result.account_status;
      status.appendChild(existingNote);
      return;
    }
    let enrolmentMessages = [];
    if (paperConsentVerified) {
      if (!result.participant_id) {
        enrolmentMessages.push('Account created; pathway enrolment could not start because the backend did not return its staff-only participant reference. Contact the data administrator.');
      } else {
      const followupDate = requestedFollowupDate;
      for (const pathway of pathways) {
        const enrolResponse = await fetch(API_BASE + '/research/participants/' + encodeURIComponent(result.participant_id) + '/enrol-pathway', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'Authorization': 'Bearer ' + AUTH_TOKEN },
          body: JSON.stringify({
            pathway_code: pathway,
            consent_confirmed: true,
            consent_version: consentVersion,
            consent_date: consentDate,
            approved_data_use_scopes: [pathway],
            follow_up_permission: followUpPermission,
            data_sharing_permission: false
          })
        });
        const enrolResult = await enrolResponse.json().catch(() => ({}));
        if (!enrolResponse.ok) { enrolmentMessages.push(pathway + ' not enrolled: ' + (enrolResult.detail || 'server rejected enrolment')); continue; }
        enrolmentMessages.push(pathway + ' enrolled');
        const enrolmentId = enrolResult.pathway_enrolment?.pathway_enrolment_id;
        if (followupDate && enrolmentId) {
          const dueResponse = await fetch(API_BASE + '/research/pathways/' + encodeURIComponent(enrolmentId) + '/follow-ups', {
            method: 'POST', headers: { 'Content-Type': 'application/json', 'Authorization': 'Bearer ' + AUTH_TOKEN },
            body: JSON.stringify({ follow_up_sequence: 1, planned_due_date: followupDate })
          });
          const dueResult = await dueResponse.json().catch(() => ({}));
          enrolmentMessages.push(dueResponse.ok ? pathway + ' first follow-up scheduled' : pathway + ' follow-up not scheduled: ' + (dueResult.detail || 'server rejected schedule'));
        }
      }
      }
    } else {
      enrolmentMessages.push('Account created; pathway enrolment is pending external paper-consent verification.');
    }
    const id = document.createElement('strong');
    id.textContent = 'ANHI Participant ID: ' + result.participant_code;
    id.style.display = 'block'; id.style.marginTop = '.6rem';
    status.appendChild(id);
    const code = document.createElement('strong');
    code.textContent = 'One-time activation code: ' + result.activation_code;
    code.style.display = 'block'; code.style.marginTop = '.4rem';
    status.appendChild(code);
    const warning = document.createElement('p');
    warning.textContent = 'This code is shown once. Give it directly to the participant through the approved private handover. Do not copy it into research notes.';
    warning.style.color = 'var(--amber)'; warning.style.marginTop = '.5rem';
    status.appendChild(warning);
    const enrolmentNote = document.createElement('p');
    enrolmentNote.textContent = enrolmentMessages.join(' · ');
    enrolmentNote.style.marginTop = '.55rem';
    status.appendChild(enrolmentNote);
    toast('ANHI participant account created. Complete the private activation handover.');
  } catch (error) {
    status.textContent = error.message || 'Registration failed.';
  } finally {
    button.disabled = false; button.textContent = 'Create participant account';
  }
}
async function handleANHIParticipantActivate() {
  const participant_code = (document.getElementById('anhi-activate-code')?.value || '').trim().toUpperCase();
  const activation_code = (document.getElementById('anhi-activation-code')?.value || '').trim();
  const password = document.getElementById('anhi-activation-password')?.value || '';
  const status = document.getElementById('anhi-participant-auth-status');
  const button = document.getElementById('anhi-activate-submit');
  if (password.length < 12) { status.textContent = 'Choose a password of at least 12 characters.'; return; }
  button.disabled = true; button.textContent = 'Activating…';
  try {
    const response = await fetch(API_BASE + '/participants/activate', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ participant_code, activation_code, password })
    });
    const result = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(result.detail || 'Account activation failed.');
    establishANHIParticipantSession(result, participant_code);
    document.getElementById('modal-participant-auth').classList.remove('open');
    await loadANHIParticipantAccount();
    toast('Your ANHI participant account is active.');
  } catch (error) { status.textContent = error.message || 'Activation failed.'; }
  finally { button.disabled = false; button.textContent = 'Activate account'; }
}
async function handleANHIParticipantLogin() {
  const participant_code = (document.getElementById('anhi-login-code')?.value || '').trim().toUpperCase();
  const password = document.getElementById('anhi-login-password')?.value || '';
  const status = document.getElementById('anhi-participant-auth-status');
  const button = document.getElementById('anhi-login-submit');
  if (!participant_code || !password) { status.textContent = 'Enter your ANHI Participant ID and password.'; return; }
  button.disabled = true; button.textContent = 'Signing in…';
  try {
    const response = await fetch(API_BASE + '/participants/login', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ participant_code, password })
    });
    const result = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(result.detail || 'Participant sign-in failed.');
    establishANHIParticipantSession(result, participant_code);
    document.getElementById('modal-participant-auth').classList.remove('open');
    await loadANHIParticipantAccount();
    toast('Welcome back to ANHI.');
  } catch (error) { status.textContent = error.message || 'Sign-in failed.'; }
  finally { button.disabled = false; button.textContent = 'Sign in'; }
}
function establishANHIParticipantSession(result, fallbackCode) {
  ['anh_access_token', 'anh_role', 'anh_username', 'anh_participant_token', 'anh_research_id'].forEach(key => sessionStorage.removeItem(key));
  AUTH_TOKEN = '';
  SESSION.researcher = false; SESSION.admin = false;
  const code = result.participant?.participant_code || fallbackCode;
  sessionStorage.setItem('anhi_participant_account_token', result.access_token);
  sessionStorage.setItem('anhi_participant_code', code);
  SESSION.user = { id: code, role: 'participant' };
  SESSION.participant = true;
  SESSION.registryParticipant = true;
  applyAccessView();
}
async function loadANHIParticipantAccount() {
  const token = currentANHIParticipantToken();
  if (!token) return;
  const panel = document.getElementById('anhi-account-profile');
  const modal = document.getElementById('modal-participant-account');
  if (modal) modal.classList.add('open');
  if (panel) panel.textContent = 'Loading your saved profile and visit history…';
  try {
    const [meResponse, visitsResponse] = await Promise.all([
      fetch(API_BASE + '/participants/me', { headers: { 'Authorization': 'Bearer ' + token }, cache: 'no-store' }),
      fetch(API_BASE + '/participants/visits/history', { headers: { 'Authorization': 'Bearer ' + token }, cache: 'no-store' })
    ]);
    const me = await meResponse.json().catch(() => ({}));
    const visits = await visitsResponse.json().catch(() => ({}));
    if (!meResponse.ok) throw new Error(me.detail || 'Participant profile could not be loaded.');
    if (!visitsResponse.ok) throw new Error(visits.detail || 'Visit history could not be loaded.');
    const code = me.participant?.participant_code || sessionStorage.getItem('anhi_participant_code') || '';
    document.getElementById('anhi-account-code').textContent = 'ANHI Participant ID: ' + code;
    const profile = me.profile?.profile_data || {};
    if (Object.keys(profile).length) applyANHIProfileToDashboard(profile);
    const rows = (visits.visits || []).map(v =>
      '<tr><td>' + escapeHtml(v.visit_sequence) + '</td><td>' + escapeHtml(v.visit_date) +
      '</td><td>' + escapeHtml((v.pathways || []).map(p => p.pathway_code + ' · ' + p.pathway_assessment_type).join(', ')) +
      '</td><td>' + escapeHtml(v.visit_completion_status) + '</td></tr>'
    ).join('');
    panel.innerHTML = '<p><strong>Saved shared profile:</strong> ' + (Object.keys(profile).length ? 'Available' : 'Not yet completed') +
      '</p><p><strong>Enrolled pathways:</strong> ' + escapeHtml((me.pathways || []).map(p => p.pathway_code).join(', ') || 'Not yet enrolled') +
      '</p><h3 style="margin:.8rem 0;">Visit history</h3><div style="overflow:auto;"><table class="data-table"><thead><tr><th>Visit</th><th>Date</th><th>Pathways</th><th>Status</th></tr></thead><tbody>' +
      (rows || '<tr><td colspan="4">No completed visits yet.</td></tr>') + '</tbody></table></div>';
  } catch (error) { if (panel) panel.textContent = error.message || 'Account information unavailable.'; }
}

function applyANHIProfileToDashboard(profileData) {
  if (!profileData || typeof profileData !== 'object') return;
  window.ANI_PROFILE = {
    demographics: profileData.demographics || {},
    bodyMeasurements: profileData.bodyMeasurements || {},
    education: profileData.education ?? null,
    educationChoice: profileData.educationChoice || '',
    location: profileData.location || {},
    language: profileData.language || 'en'
  };
  if (profileData.nutritionCheckin) window._lastNutrition = profileData.nutritionCheckin;
  if (profileData.stressCheckin) window._lastStress = profileData.stressCheckin;
  const p = window.ANI_PROFILE;
  const values = {
    'ani-profile-age': p.demographics.age,
    'ani-profile-sex': p.demographics.sex,
    'ani-profile-height': p.bodyMeasurements.height,
    'ani-profile-weight': p.bodyMeasurements.weight,
    'ani-profile-blood': p.demographics.bloodGroup,
    'ani-profile-genotype': p.demographics.genotype,
    'ani-profile-education': p.educationChoice,
    'ani-profile-language': p.language,
    'ani-profile-country': p.location.country,
    'ani-profile-region': p.location.region
  };
  Object.entries(values).forEach(([id, value]) => {
    const el = document.getElementById(id);
    if (el && value !== undefined && value !== null) el.value = String(value);
  });
  if (p.location.country && typeof updateProvinces === 'function') {
    updateProvinces('ani-profile');
    const province = document.getElementById('ani-profile-province');
    if (province) province.value = p.location.province || '';
  }
  if (p.location.region && typeof updateEthnicities === 'function') {
    updateEthnicities('ani-profile');
    const ethnicity = document.getElementById('ani-profile-ethnicity');
    if (ethnicity) ethnicity.value = p.location.ethnicity || '';
  }
  if (typeof syncANILocationToAssessments === 'function') syncANILocationToAssessments();
  if (typeof updateANIJourney === 'function') updateANIJourney();
}
async function persistANHISharedProfile() {
  const token = currentANHIParticipantToken();
  if (!token || !window.ANI_PROFILE) return;
  const profile = {
    ...window.ANI_PROFILE,
    nutritionCheckin: window._lastNutrition || null,
    stressCheckin: window._lastStress || null
  };
  const status = document.getElementById('ani-profile-status');
  try {
    const response = await fetch(API_BASE + '/participants/profile', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json', 'Authorization': 'Bearer ' + token },
      body: JSON.stringify({ profile_data: profile, update_reason: 'Shared Stroke and Cognitive health profile update' })
    });
    const result = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(result.detail || 'The shared profile could not be saved to your ANHI account.');
    if (status) status.textContent = 'Shared profile saved to your ANHI account and applied to both assessment pathways.';
  } catch (error) {
    if (status) status.textContent = error.message || 'Shared profile could not be synchronised. Your current session still has the entered values.';
    toast(error.message || 'Shared profile synchronisation failed.');
  }
}

async function saveANHIRegistryVisit(table, payload) {
  const token = currentANHIParticipantToken();
  if (!token) throw new Error('Please sign in to your ANHI participant account.');
  const pathway = table === 'stroke_predictions' ? 'stroke' : table === 'alzheimer_predictions' ? 'cognitive' : null;
  if (!pathway) return { handled: false };
  const assessment = { ...(payload || {}) };
  const response = await fetch(API_BASE + '/participants/visits', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'Authorization': 'Bearer ' + token },
    body: JSON.stringify({
      visit_date: assessment.assessment_date || new Date().toISOString().slice(0, 10),
      pathways: [pathway],
      assessments: { [pathway]: assessment }
    })
  });
  const result = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(result.detail || 'Your ANHI assessment could not be saved to your visit history.');
  return { handled: true, saved: true, visit: result };
}
async function logoutANHIParticipant() {
  const token = currentANHIParticipantToken();
  if (token) {
    try { await fetch(API_BASE + '/participants/logout', { method: 'POST', headers: { 'Authorization': 'Bearer ' + token } }); }
    catch (error) { console.warn('Participant logout could not reach the server:', error); }
  }
  ['anhi_participant_account_token', 'anhi_participant_code'].forEach(key => sessionStorage.removeItem(key));
  SESSION.registryParticipant = false;
  SESSION.participant = false;
  SESSION.user = null;
  applyAccessView();
}

// Restore a participant or researcher session only after all dashboard scripts are available.
document.addEventListener('DOMContentLoaded', function () {
  if (typeof restoreBrowserSession === 'function') restoreBrowserSession();
});
