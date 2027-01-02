//------------------------------------------------------------------------------
// ML Agent Controller
// Main loop that sends observations to Python and executes actions.
// Reward computation happens in Python (train_ppo.py) for easy tuning.
// Protocol: obs_json|gem_delta|oob|done
//------------------------------------------------------------------------------

$MLAgent::Enabled = false;
$MLAgent::UpdateInterval = 16; // 60 Hz (16ms) - matches game physics tick rate
$MLAgent::AutoStart = true;  // Auto-start when Hunt mode begins
$MLAgent::TrainingSpeed = 3.0;  // Game speed multiplier (1.0 = normal, 3.0 = 3x speed, etc.)
$MLAgent::DiagnosticMode = false; // When true: send obs but don't execute actions or change speed
$MLAgent::DynamicsLive = false; // Opt-in separate-probe telemetry; normal observations unchanged.
$MLAgent::PowYawHoldTicks = 12;   // 2026-10-02: ticks the powerup yaw (action word 8) overrides the steering yaw after a
                                  // use (the key fires 2 decisions = 8 ticks later; Super Speed takes the yaw then)
$MLAgent::SSYawFix = false;      // Opt-in local training probe: release consumed SS yaw; preserve input direction.
$MLAgent::RecordMode = false;     // When true (with DiagnosticMode): append the human's inputs to each message
// Lockstep experiment (2026-09-16), OFF. Idea: freeze the simulation (tiny
// time scale) after each observation until the reply arrives, so physics
// never runs on a stale action. Measured: time scale 0 made the engine catch
// up the frozen wall time on resume (sim ran at 2x the request); 0.001 gave
// no benefit over the plain async bridge (duplicated observation states
// still appear above 15x, trajectory drift was worse at 20x) and the engine
// echoes every time-scale change to the console log, two lines per tick.
// The clean operating point is the async bridge at <= 10x per instance
// (throughput_probe.py: 0 duplicated states, 0.43 u drift after a 3 s
// maneuver vs 1x). Kept for reference; do not enable for training.
$MLAgent::Lockstep = false;
$MLAgent::LockstepScale = 0.001;
// Observation frame is ALWAYS the world frame (yaw 0), for training, play and
// recording alike (2026-09-14). Before this the observer rotated everything by
// $MP::MyMarble.getCameraYaw(), which is set by the spawn trigger's rotation
// (0/90/180/-90 deg on King of the Marble) and is NOT reset by
// setMarbleCamYaw(0), so the policy's frame changed with every spawn: the
// terrain observation (sampled from the obs position as if world) was wrong in
// 3 of 4 games and human demos (recorded in the world frame) did not transfer.
// The engine still applies F/B/L/R relative to the marble camera, so
// MLAgent::executeAction rotates the world-frame command into the camera frame.
$AIObserver::ForceYaw = 0;

// Fixed action delay (2026-09-16). The bridge is asynchronous: the engine
// reads socket replies only when it services network events, so the number
// of ticks between an observation going out and its reply being applied
// depended on the time scale (measured with action_latency_probe.py: 2 ticks
// at 1x, 2-3 at 3x, 3-6 at 10x) and jittered tick to tick. Now every
// observation carries its tick number (last "|" field) and a reply that ends
// in ",t<tick>" is applied exactly at tick <tick> + ActionDelay, whatever the
// speed. Replies without the tag (probes, recorder, control words) apply on
// the next update as before. ActionDelay must exceed the worst reply lag at
// the training speed (5 ticks at 10x), or replies land late and apply at once
// (counted in $AIBridge::LateReplies, echoed at each game end).
// OFF by default (0): verified 2026-09-16 that it makes the message-level
// latency a constant K+1 at every speed, but the engine's frame loop
// (main.cc processElapsedTime: serverProcess, then ALL script timers of the
// frame, then clientProcess) means only the LAST script update of a wall
// frame reaches the physics anyway, so the delay adds latency without adding
// determinism. Kept for experiments: the Python side may send "DELAY n".
$MLAgent::ActionDelay = 0;

$MLAgent::Tick = 0;                 // monotonic across rounds and reconnects
$MLAgent::LoopGen = 0;              // update-loop generation (see MLAgent::start)
$MLAgent::StartPending = false;
$AIBridge::DelayedMode = false;     // true once a tagged reply has arrived
$AIBridge::DelayedReplies = 0;
$AIBridge::LateReplies = 0;
$AIBridge::HeldTicks = 0;

// State tracking (reward computation is in Python)
$MLAgent::LastGemScore = 0;
$MLAgent::WasOOB = false;
$MLAgent::OOBRespawnSchedule = "";
$MLAgent::AutomaticOOBKeyRequests = 0;

// Local training replay helpers stay dormant until the Python test/trainer opts in.
exec("./trainingReplay.cs");

function MLAgent::liveDynamicsGameContext() {
    %cl = (isObject(ClientGroup) && ClientGroup.getCount() > 0) ? ClientGroup.getObject(0) : 0;
    if (!isObject(%cl)) return "{\"available\":false}";
    return "{\"available\":true,\"respawns\":" @ (%cl.respawns + 0)
        @ ",\"automatic_oob_key_requests\":" @ ($MLAgent::AutomaticOOBKeyRequests + 0)
        @ ",\"pending_automatic_oob\":" @ (isEventPending($MLAgent::OOBRespawnSchedule) ? "true" : "false")
        @ ",\"can_quick_respawn\":" @ (%cl.canQuickRespawn ? "true" : "false")
        @ ",\"platforms\":" @ MLAgent::liveDynamicsPlatforms() @ "}";
}

function MLAgent::liveDynamicsPlatforms() {
    // 2027-01-01 moving floors: every moving platform the marble's physics touches (the client's PathedInterior objects):
    // [id, path time ms, target (-1 loops, -2 loops backward, >= 0 travels there and stops), x, y, z]. Read-only.
    // The planner places each platform on its path from this (nav/marble_dynamics/movers.py). "[]" on maps without any.
    if (!isObject(ServerConnection)) return "[]";
    // the list of platform objects is built once per loaded mission and again if one of them is gone (a new load)
    %key = ServerConnection.getId() @ ":" @ $Server::MissionFile;
    %fresh = ($MLAgent::PlatformListFor $= %key);
    for (%i = 0; %fresh && %i < $MLAgent::PlatformCount; %i++)
        if (!isObject($MLAgent::PlatformObject[%i])) %fresh = false;
    if (!%fresh) {
        $MLAgent::PlatformListFor = %key;
        $MLAgent::PlatformCount = 0;
        for (%i = 0; %i < ServerConnection.getCount(); %i++) {
            %o = ServerConnection.getObject(%i);
            if (%o.getClassName() $= "PathedInterior") { $MLAgent::PlatformObject[$MLAgent::PlatformCount] = %o; $MLAgent::PlatformCount++; }
        }
    }
    %out = "";
    for (%i = 0; %i < $MLAgent::PlatformCount; %i++) {
        %o = $MLAgent::PlatformObject[%i];
        if (!isObject(%o)) continue;
        %p = %o.getPosition();
        %out = %out @ (%out $= "" ? "" : ",") @ "[" @ %o.getId() @ "," @ %o.getPathPosition() @ "," @ %o.getTargetPosition()
            @ "," @ getWord(%p, 0) @ "," @ getWord(%p, 1) @ "," @ getWord(%p, 2) @ "]";
    }
    return "[" @ %out @ "]";
}

function MLAgent::liveDynamicsItems() {
    // Live items are separate from static collision geometry. Export native
    // world boxes and IDs; actual game score still confirms every pickup.
    %items = ""; %count = 0;
    if (!isObject(ServerConnection)) return "[]";
    for (%i = 0; %i < ServerConnection.getCount(); %i++) {
        %o = ServerConnection.getObject(%i);
        if (!(%o.getType() & $TypeMasks::ItemObjectType) || %o.isHidden()) continue;
        %db = %o.getDataBlock(); %gem = %db.classname $= "Gem";
        %power = AIObserver::powerupType(%db);
        if (!%gem && %power == 0) continue;
        %items = %items @ (%count ? "," : "") @ "{\"id\":" @ %o.getId()
            @ ",\"gem\":" @ (%gem ? "true" : "false") @ ",\"powerup\":" @ %power
            @ ",\"position\":" @ MLReplay::array(%o.getPosition())
            @ ",\"bounds\":" @ MLReplay::array(%o.getWorldBox())
            @ ",\"value\":" @ (%gem ? AIObserver::getGemValue(%o) : 0) @ "}";
        %count++;
    }
    return "[" @ %items @ "]";
}

function MLAgent::liveDynamicsBlast() {
    // Read-only context for the opt-in mechanics probe. Keep mode-specific
    // actuation visible so the predictor can refuse unsupported rules.
    return "{\"value\":" @ ($MP::BlastValue + 0)
        @ ",\"special\":" @ ($MP::SpecialBlast ? "true" : "false")
        @ ",\"enabled\":" @ (shouldEnableBlast() ? "true" : "false")
        @ ",\"charging\":" @ (shouldUpdateBlast() ? "true" : "false")
        @ ",\"required\":" @ ($MP::BlastRequiredAmount + 0)
        @ ",\"charge_ms\":" @ ($MP::BlastChargeTime + 0)
        @ ",\"power\":" @ ($MP::BlastPower + 0)
        @ ",\"special_power\":" @ ($MP::BlastRechargePower + 0)
        @ ",\"triple\":" @ (($MP::PartyTripleBlast || ($Game::IsMode["challenge"] && $CurrentWeeklyChallenge.tripleBlast)) ? "true" : "false")
        @ ",\"frozen\":" @ ($Client::Frozen ? "true" : "false")
        @ ",\"fireball\":" @ ($Client::FireballActive ? "true" : "false")
        @ ",\"cannon\":" @ (isCannonActive() ? "true" : "false") @ "}";
}

function MLAgent::livePhysicsProfile(%mega) {
    if ($MLAgent::ProfileRevision[%mega] $= $Physics::ProfileRevision && $MLAgent::PhysicsProfile[%mega] !$= "")
        return $MLAgent::PhysicsProfile[%mega];
    %fields = "maxRollVelocity angularAcceleration brakingAcceleration staticFriction kineticFriction bounceKineticFriction gravity maxDotSlide bounceRestitution airAcceleration jumpImpulse minBounceVel mass";
    %keys = "max_roll_velocity angular_acceleration braking_acceleration static_friction kinetic_friction bounce_kinetic_friction gravity max_dot_slide bounce_restitution air_acceleration jump_impulse min_bounce_velocity mass";
    %json = "{";
    for (%i = 0; %i < getWordCount(%fields); %i++) {
        %field = getWord(%fields, %i);
        %value = (%mega ? $Physics::MegaValue[%field] : $Physics::NormalValue[%field]);
        if (%value $= "") return "null";
        if (%i) %json = %json @ ",";
        %json = %json @ "\"" @ getWord(%keys, %i) @ "\":" @ (%value + 0);
    }
    $MLAgent::ProfileRevision[%mega] = $Physics::ProfileRevision;
    $MLAgent::PhysicsProfile[%mega] = %json @ "}";
    return $MLAgent::PhysicsProfile[%mega];
}

function MLAgent::liveDynamicsInventory() {
    // The engine's held ID excludes script-only Mega. Read the same inventory
    // and schedule as AIObserver, without changing game state or normal obs.
    %player = -1; %held = 0; %mega = $Client::MegaMarble; %left = 0; %timer = false; %normalRadius = 0;
    %megaRadius = 0; %duration = 10000; %restoreType = 0; %restoreLeft = -1;
    if (isObject(ClientGroup) && ClientGroup.getCount() > 0)
        %player = ClientGroup.getObject(0).player;
    if (isObject(%player)) {
        if (isObject(%player.powerUpData)) %held = AIObserver::powerupType(%player.powerUpData);
        %mega = %player.megaMarble || MissionInfo.mega;
        %timer = isEventPending(%player.megaSchedule);
        if (%timer) %left = getEventTimeLeft(%player.megaSchedule);
        if (isObject(%player.client)) {
            %choice = %player.client.getMarbleChoice(); %db = getField(%choice, 0);
            if (isObject(%db)) {
                %normalRadius = (getField(%choice, 2) ? %db.scale : %db.getCollisionRadius());
                %megaRadius = (getField(%choice, 2) ? %db.megaScale : 0);
            }
        }
        if (isObject(%player.powerUpObj) && %player.powerUpObj.timeout > 0)
            %duration = %player.powerUpObj.timeout;
        if ($MPPref::Server::CompetitiveMode && mp() && !$Game::isMode["coop"] && $Game::isMode["hunt"])
            %duration = 5000;
        if (isEventPending(%player.powerupRespawn) && isObject(%player.mlRestorePowerupData)) {
            %restoreLeft = getEventTimeLeft(%player.powerupRespawn);
            %restoreType = AIObserver::powerupType(%player.mlRestorePowerupData);
        }
    } else if (isObject($MP::MyMarble)) {
        %held = ($MP::FastPowerups ? $MP::MyMarble._powerUpId : $MP::MyMarble.powerUpId) + 0;
        %timer = isEventPending($MP::MyMarble.unMega);
        if (%timer) %left = getEventTimeLeft($MP::MyMarble.unMega);
    }
    return "{\"held_type\":" @ %held @ ",\"mega_active\":" @ (%mega ? "true" : "false")
        @ ",\"mega_timer_known\":" @ (%timer ? "true" : "false") @ ",\"mega_left_ms\":" @ %left
        @ ",\"normal_radius\":" @ (%normalRadius + 0)
        @ ",\"permanent_mega\":" @ (MissionInfo.mega ? "true" : "false")
        @ ",\"mega_radius\":" @ (%megaRadius + 0) @ ",\"mega_duration_ms\":" @ (%duration + 0)
        @ ",\"use_latched\":" @ ($MLAgent::PowUseSent ? "true" : "false")
        @ ",\"restore_type\":" @ %restoreType @ ",\"restore_left_ms\":" @ %restoreLeft
        @ ",\"normal_parameters\":" @ MLAgent::livePhysicsProfile(false)
        @ ",\"mega_parameters\":" @ MLAgent::livePhysicsProfile(true) @ "}";
}

function MLAgent::start() {
    if ($MLAgent::Enabled) {
        echo("MLAgent: Already running");
        return;
    }
    // A second start() while startLoop was still pending (GO and autoRestart both
    // call start) used to create a SECOND update loop: twice the messages per sim
    // second, so a 4-message decision was 32 ms instead of 64 (found 2026-09-17).
    if ($MLAgent::StartPending) {
        echo("MLAgent: start already pending");
        return;
    }
    $MLAgent::StartPending = true;
    // Never sleep when the window is in the background (2026-09-15). The
    // default $Pref::backgroundSleepTime = 200 ms made the engine step physics
    // in coarse chunks whenever the window lost focus: rounds took 124 s of
    // wall time instead of 64, the marble drove drunk on the changed dynamics
    // and the trainer learned from three hours of it. The trainer also guards
    // itself (real-time factor per rollout), but the game must not slow down.
    $Pref::backgroundSleepTime = 0;
    echo("MLAgent: backgroundSleepTime set to 0 (no throttling when the window is in the background)");

    // Connect to Python server
    if (!AIBridge::connect("", "")) {
        error("MLAgent: Failed to connect to Python server");
        return;
    }

    // Wait a moment for connection (not needed when the socket is already up, e.g. after a round restart:
    // 2026-09-26, so the pre-spin countdown is not cut short by half a second)
    schedule($AIBridge::Connected ? 0 : 500, 0, "MLAgent::startLoop");
}

function MLAgent::startLoop() {
    if (!$AIBridge::Connected) {
        // Python server not up yet (or restarting): keep trying every 2 s for
        // as long as the round runs. Rounds restart by themselves (onGameEnd),
        // so a game launched before its trainer connects as soon as it appears.
        $MLAgent::ConnectAttempts++;
        if ($MLAgent::ConnectAttempts == 1 || $MLAgent::ConnectAttempts % 15 == 0)
            echo("MLAgent: Python server not reachable on " @ $AIBridge::Host @ ":" @ $AIBridge::Port @ ", retrying (attempt " @ $MLAgent::ConnectAttempts @ ")");
        if ($Game::Running) {
            AIBridge::disconnect();
            AIBridge::connect("", "");
            schedule(2000, 0, "MLAgent::startLoop");
        } else {
            $MLAgent::StartPending = false;
        }
        return;
    }
    $MLAgent::ConnectAttempts = 0;
    $MLAgent::StartPending = false;
    // One loop only: a new generation invalidates every update() still scheduled
    // by an older loop, and any pending schedule is cancelled.
    $MLAgent::LoopGen++;
    if ($MLAgent::UpdateSchedule !$= "") {
        cancel($MLAgent::UpdateSchedule);
        $MLAgent::UpdateSchedule = "";
    }

    echo("MLAgent: Starting update loop at " @ (1000 / $MLAgent::UpdateInterval) @ " Hz");
    $MLAgent::Enabled = true;
    $MLAgent::StepCount = 0;
    $MLAgent::EpisodeStartTime = getRealTime();

    // Speed up game simulation for faster training (skip in diagnostic mode)
    if (!$MLAgent::DiagnosticMode) {
        setTimeScale($MLAgent::TrainingSpeed);
        echo("MLAgent: Set game speed to " @ $MLAgent::TrainingSpeed @ "x for faster training");
    } else {
        echo("MLAgent: DIAGNOSTIC MODE — normal speed, player controls marble");
    }

    // Initialize state
    $MLAgent::LastGemScore = PlayGui.gemCount;
    $MLAgent::GameStartGemScore = PlayGui.gemCount;  // Baseline for full-game gem count
    $MLAgent::WasOOB = false;
    $MLAgent::EpisodeShouldEnd = false;
    $MLAgent::TimerStarted = false;
    $MLAgent::CountdownTicks = 0;       // the countdown settle restarts every round (see MLAgent::inCountdown)

    MLAgent::update($MLAgent::LoopGen);
}

function MLAgent::stop() {
    if (!$MLAgent::Enabled) {
        return;
    }

    echo("MLAgent: Stopping (completed " @ $MLAgent::StepCount @ " steps)");
    $MLAgent::Enabled = false;
    cancel($MLAgent::OOBRespawnSchedule);
    $MLAgent::OOBRespawnSchedule = "";

    // Cancel scheduled update
    if ($MLAgent::UpdateSchedule !$= "") {
        cancel($MLAgent::UpdateSchedule);
        $MLAgent::UpdateSchedule = "";
    }

    // Clear inputs
    AIAgent::clearInputs();

    // Reset game speed to normal
    setTimeScale(1.0);
    echo("MLAgent: Reset game speed to normal");

    // Disconnect from server
    AIBridge::disconnect();
}

function MLAgent::update(%gen) {
    if (%gen !$= $MLAgent::LoopGen) {
        return;                  // an update from a superseded loop
    }
    if (!$MLAgent::Enabled) {
        return;
    }

    // Enforce time scale every update (game code may reset it)
    // Skip in diagnostic mode — player controls game speed
    if (!$MLAgent::DiagnosticMode && getTimeScale() != $MLAgent::TrainingSpeed) {
        setTimeScale($MLAgent::TrainingSpeed);
    }

    // Check if we're in a valid game state
    if (!isObject($MP::MyMarble) || !$Game::Running) {
        // Not in game, try again later
        $MLAgent::UpdateSchedule = schedule($MLAgent::UpdateInterval, 0, "MLAgent::update", $MLAgent::LoopGen);
        return;
    }

    // The marble object is recreated on spawn, so re-apply the fixed view yaw per marble.
    if ($MLAgent::ViewYawOn && $MLAgent::ViewYawApplied !$= $MP::MyMarble.getId()) {
        $MP::MyMarble.setViewYaw($MLAgent::ViewYaw);
        $MLAgent::ViewYawApplied = $MP::MyMarble.getId();
    }

    // Wait for the timer to actually start before collecting observations.
    // After restartLevel, there's a brief window where $Game::Running is true
    // but the timer still shows 300,000ms (expired from last round). Steps
    // taken during this dead zone produce garbage data (marble at origin,
    // zero velocity, expired timer). Wait until currentTime < total time.
    // Only applies at episode start — once we've seen a valid timer, we let
    // the episode run to natural completion and send done=1 normally.
    //
    // PRE-SPIN (2026-09-26, operator): the Ready/Set countdown is PLAYED, not skipped. During it the
    // marble sits on its pad in Start mode, where the engine zeroes friction and horizontal velocity but
    // still applies the control torque (marble.cc, mMode == 2), so input spins the marble in place and GO
    // turns that spin into speed, as a human does. MLAgent::inCountdown() tells the countdown apart from
    // the dead zone above. Recording / diagnostic mode keeps the old behaviour.
    if (!$MLAgent::TimerStarted && isObject(MissionInfo) && MissionInfo.time > 0) {
        if (PlayGui.currentTime >= MissionInfo.time) {
            if ($MLAgent::DiagnosticMode || !MLAgent::inCountdown()) {
                $MLAgent::UpdateSchedule = schedule($MLAgent::UpdateInterval, 0, "MLAgent::update", $MLAgent::LoopGen);
                return;
            }
        } else {
            $MLAgent::TimerStarted = true;
        }
    }

    MLReplay::beforeObservation();
    // 1. Collect observation
    %obs = AIObserver::collectState();

    // If this is the OOB step, override the position with the saved
    // edge position so the network associates the penalty with the edge,
    // not the spawn point it just respawned to.
    if ($MLAgent::WasOOB && $MLAgent::OOBPosX !$= "") {
        %obs.selfPosX = $MLAgent::OOBPosX;
        %obs.selfPosY = $MLAgent::OOBPosY;
        %obs.selfPosZ = $MLAgent::OOBPosZ;
        $MLAgent::OOBPosX = "";
    }

    // 2. Capture OOB flag and clear it
    %oobFlag = $MLAgent::WasOOB ? 1 : 0;
    $MLAgent::WasOOB = false;

    // 3. Compute gem delta (Python computes the actual reward)
    %currentGemScore = PlayGui.gemCount;
    %gemDelta = %currentGemScore - $MLAgent::LastGemScore;
    $MLAgent::LastGemScore = %currentGemScore;

    // 4. Check if episode is done
    %done = MLAgent::checkDone();

    // 5. Build message: obs_json|gemDelta|oob|done
    %json = AIObserver::serializeToJSON(%obs);
    %msg = %json @ "|" @ %gemDelta @ "|" @ %oobFlag @ "|" @ %done;

    // Recording mode: append what the human is doing this tick so Python can
    // turn it into the agent's action format (see ml_agent/record_demos.py):
    //   |forward,backward,left,right,jump,usePowerup,cameraYaw
    // Movement values are the engine's move inputs (0/1 from keys, scaled by
    // $Game::MovementSpeedMultiplier); jump/usePowerup are 1 while held. The
    // camera yaw is the human's live camera, needed to rotate their key
    // direction into the fixed frame the observations are in.
    if ($MLAgent::RecordMode) {
        %msg = %msg @ "|" @ ($mvForwardAction + 0) @ "," @ ($mvBackwardAction + 0) @ ","
                    @ ($mvLeftAction + 0) @ "," @ ($mvRightAction + 0) @ ","
                    @ ($mvTriggerCount2 + 0) @ "," @ ($mvTriggerCount0 + 0) @ ","
                    @ ($MP::MyMarble.getCameraYaw() + 0);
    }

    // Tick number: always the last field, so the reply can name the tick it
    // answers (fixed action delay, see $MLAgent::ActionDelay).
    $MLAgent::Tick++;
    if ($MLAgent::DynamicsLive && isFunction("aiDynamicsProbeAvailable")) {
        %native = $MP::MyMarble.aiLiveDynamicsJSON();
        %pending = strreplace($AIBridge::LastAction, ",", " ");
        %bridge = "[";
        for (%di = 0; %di < 9; %di++) {
            %word = getWord(%pending, %di);
            if (%word $= "" || strpos(%word, "t") == 0) %word = "0";
            // Keep the actual decimal reply text. Converting through +0 here
            // rounds to six significant digits and loses input-grid boundaries.
            %bridge = %bridge @ (%di ? "," : "") @ %word;
        }
        %bridge = %bridge @ "]";
        %inputs = MLReplay::array((($mvRightAction + 0) - ($mvLeftAction + 0)) SPC
            (($mvForwardAction + 0) - ($mvBackwardAction + 0)) SPC ($mvTriggerCount2 + 0) SPC ($mvTriggerCount0 + 0));
        if (%native !$= "")
            %msg = %msg @ "|DYNAMICS:{\"native\":" @ %native @ ",\"bridge_action\":" @ %bridge
                @ ",\"input_move\":" @ %inputs @ ",\"pow_yaw_hold\":" @ ($MLAgent::PowYawHold + 0)
                @ ",\"pow_yaw\":" @ ($MLAgent::PowYaw + 0) @ ",\"items\":" @ MLAgent::liveDynamicsItems()
                @ ",\"blast\":" @ MLAgent::liveDynamicsBlast()
                @ ",\"inventory\":" @ MLAgent::liveDynamicsInventory()
                @ ",\"game_context\":" @ MLAgent::liveDynamicsGameContext() @ "}";
    }
    %msg = %msg @ "|" @ $MLAgent::Tick;

    // 6. Send to Python server and get action
    MLReplay::snapshot();
    AIBridge::sendState(%msg);
    // Engine lockstep (built engine only, $AI::Lockstep): the simulation now stands still
    // until the reply to this observation arrives (socketBridge.cs clears the flag).
    if ($AI::Lockstep && $AI::FixedStepMs > 0 && $AIBridge::Connected)
        $AI::WaitReply = true;
    // Fixed delay: the reply queued for this tick becomes the action now;
    // with nothing queued the previous action stays in force (held).
    if ($AIBridge::Queue[$MLAgent::Tick] !$= "") {
        $AIBridge::LastAction = $AIBridge::Queue[$MLAgent::Tick];
        $AIBridge::Queue[$MLAgent::Tick] = "";
    } else if ($AIBridge::DelayedMode) {
        $AIBridge::HeldTicks++;
    }
    %actionStr = $AIBridge::LastAction;
    if ($AIBridge::ControlHead < $AIBridge::ControlTail) {
        // one queued control word per tick, in arrival order (see socketBridge.cs)
        %actionStr = $AIBridge::ControlQueue[$AIBridge::ControlHead];
        $AIBridge::ControlQueue[$AIBridge::ControlHead] = "";
        $AIBridge::ControlHead++;
    }
    if ($MLAgent::Lockstep && !$MLAgent::DiagnosticMode && $AIBridge::Connected)
        setTimeScale($MLAgent::LockstepScale);   // near-frozen until onLine() delivers the reply

    // Control replies from the Python side (not actions; consumed once):
    //   "SPEED n"                       set the game speed (the trainer can now
    //                                   choose 6x itself; no console needed)
    //   "TELEPORT x y z [vx vy vz]"     move the marble (listen server: the same
    //                                   call cannon.cs uses); replay_demo.py uses
    //                                   it to start from a recorded position
    //   "FIXEDSTEP n"    built engine: advance the sim exactly n ms per frame (0 = normal timing);
    //                    the observation interval follows it (one observation per step)
    //   "LOCKSTEP 0|1"   built engine: hold the sim until each observation is answered
    //   "RENDEREVERY n"  built engine: render one frame in n while in fixed-step mode
    if (getWord(%actionStr, 0) $= "SSYAWFIX") {
        $MLAgent::SSYawFix = (getWord(%actionStr, 1) + 0) == 1 && $AI::Lockstep && $Server::Hosting && !$MLAgent::Live;
        $MLAgent::SSYawReleases = 0;
        $MLAgent::SSYawScales = 0;
        echo("MLAgent: training SS yaw fix = " @ $MLAgent::SSYawFix);
        AIBridge::sendState("DEBUG|ssyawfix=" @ ($MLAgent::SSYawFix + 0) @ "|ssyawreleases=0|ssyawscales=0");
        $AIBridge::LastAction = ""; %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "REPLAYCAPTURE") {
        $MLReplay::Enabled = (getWord(%actionStr, 1) + 0) == 1 && $AI::Lockstep && $Server::Hosting;
        if ($MLReplay::Enabled) MLReplay::init();
        $AIBridge::LastAction = ""; %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "REPLAYRESTORE") {
        MLReplay::queueRestore(getSubStr(%actionStr, 14, strlen(%actionStr) - 14));
        $AIBridge::LastAction = ""; %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "FIXEDSTEP") {
        %n = getWord(%actionStr, 1) + 0;
        $AI::FixedStepMs = %n;
        // 2026-10-06 (physics step): an optional second word sets the observation interval in ms, so the physics can
        // run in small steps like the real game (e.g. "FIXEDSTEP 16 64": four 16 ms frames per 64 ms decision). Without
        // it, one observation per step as before.
        %obsMs = getWord(%actionStr, 2) + 0;
        $MLAgent::UpdateInterval = %obsMs > 0 ? %obsMs : (%n > 0 ? %n : 16);
        echo("MLAgent: AI::FixedStepMs = " @ $AI::FixedStepMs @ ", update interval " @ $MLAgent::UpdateInterval @ " ms (Python server)");
        $AIBridge::LastAction = "";
        %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "LOCKSTEP") {
        $AI::Lockstep = (getWord(%actionStr, 1) + 0) > 0;
        $AI::WaitReply = false;
        echo("MLAgent: AI::Lockstep = " @ $AI::Lockstep @ " (Python server)");
        $AIBridge::LastAction = "";
        %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "VIEWYAW") {
        // VIEWING ONLY (engine change 2026-09-20, Marble.setViewYaw): render the third-person
        // camera at a FIXED yaw while the marble's own camera yaw keeps rotating every decision
        // to align the input square with the commanded direction (the sqrt(2) "two keys" force).
        // Render-only in the engine; physics and observations untouched. "VIEWYAW off" restores.
        %v = getWord(%actionStr, 1);
        if (%v $= "off") {
            $MLAgent::ViewYawOn = false;
            if (isObject($MP::MyMarble)) $MP::MyMarble.clearViewYaw();
        } else {
            $MLAgent::ViewYawOn = true;
            $MLAgent::ViewYaw = %v + 0;
            $MLAgent::ViewYawApplied = "";        // force re-apply on the next tick
        }
        echo("MLAgent: ViewYaw " @ (%v $= "off" ? "off" : $MLAgent::ViewYaw) @ " (Python server)");
        $AIBridge::LastAction = "";
        %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "RENDEREVERY") {
        $AI::RenderEvery = getWord(%actionStr, 1) + 0;
        echo("MLAgent: AI::RenderEvery = " @ $AI::RenderEvery @ " (Python server)");
        $AIBridge::LastAction = "";
        %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "SPEED") {
        %spd = getWord(%actionStr, 1) + 0;
        if (%spd > 0) {
            $MLAgent::TrainingSpeed = %spd;
            if (!$MLAgent::DiagnosticMode)
                setTimeScale(%spd);
            echo("MLAgent: game speed set to " @ %spd @ "x by the Python server");
        }
        $AIBridge::LastAction = "";
        %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "SPINWAIT") {
        // "SPINWAIT ms" (2026-09-29): in lockstep, busy-wait this many ms for the reply before the
        // engine sleeps 1 ms at a time (built engine $AI::SpinWaitMs, default 4). Tried against the
        // locked-session stall of 2026-09-29 (log 34): not the cause; harmless, a learned_nav session sets it.
        $AI::SpinWaitMs = getWord(%actionStr, 1) + 0;
        echo("MLAgent: AI::SpinWaitMs = " @ $AI::SpinWaitMs @ " (Python server)");
        AIBridge::sendState("DEBUG|spinwait=" @ $AI::SpinWaitMs @ "|lockstep=" @ $AI::Lockstep @ "|fixedstep=" @ $AI::FixedStepMs);
        $AIBridge::LastAction = "";
        %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "REALTIMESTEP") {
        // "REALTIMESTEP 0|1" (2026-10-19, real-time play, nav.marble_dynamics.realtime): built engine $AI::RealtimeStep
        // (marbleblast_realtime.exe), each fixed step waits for its own slot of wall clock, so with FIXEDSTEP 16 a frame
        // is simulated and drawn every 16 ms instead of four frames back-to-back when a 64 ms reply arrives. Physics
        // unchanged. The reply says whether this exe has it: an engine integer drops the "x" of "2x", a script variable keeps it.
        $AI::RealtimeStep = "2x";
        %engine = $AI::RealtimeStep $= "2";
        $AI::RealtimeStep = (getWord(%actionStr, 1) + 0) > 0;
        echo("MLAgent: AI::RealtimeStep = " @ $AI::RealtimeStep @ (%engine ? "" : " (not in this exe)") @ " (Python server)");
        AIBridge::sendState("DEBUG|realtime_step|" @ (%engine + 0) @ "|" @ ($AI::RealtimeStep + 0));
        $AIBridge::LastAction = ""; %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "SLOWLOG") {
        // "SLOWLOG ms" (2026-09-30, diagnostic): main-loop stages slower than this are logged by the engine
        $AI::SlowLogMs = getWord(%actionStr, 1) + 0;
        $AIBridge::LastAction = "";
        %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "SLEEPTIME") {
        // Probe control: background sleep pref (ms per frame when unfocused)
        $Pref::backgroundSleepTime = getWord(%actionStr, 1) + 0;
        echo("MLAgent: backgroundSleepTime set to " @ $Pref::backgroundSleepTime @ " by the Python server");
        $AIBridge::LastAction = "";
        %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "MAXFPS") {
        // Probe control: frame-rate cap (setMaxFPS takes a frame period in ms; 0 = uncapped)
        %fps = getWord(%actionStr, 1) + 0;
        setMaxFPS(%fps > 0 ? 1000 / %fps : 0);
        echo("MLAgent: setMaxFPS for " @ %fps @ " fps by the Python server");
        $AIBridge::LastAction = "";
        %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "TELEPORT") {
        if (isObject($MP::MyMarble)) {
            %tp = getWord(%actionStr, 1) SPC getWord(%actionStr, 2) SPC getWord(%actionStr, 3) SPC "1 0 0 0";
            $MP::MyMarble.setTransform(%tp);
            if (getWord(%actionStr, 4) !$= "")
                $MP::MyMarble.setVelocity(getWord(%actionStr, 4) SPC getWord(%actionStr, 5) SPC getWord(%actionStr, 6));
            // a teleported marble kept its SPIN, which turned into a roll in an arbitrary
            // direction on landing (the navigator's "wrong direction" segments, 2026-09-17).
            // Reset both the client marble and the server-side player object.
            // 2026-09-26 (physics plan): optional words 7-9 set the spin instead of zeroing it,
            // so a teleported marble can start rolling without skidding: TELEPORT x y z vx vy vz wx wy wz
            %spin = (getWord(%actionStr, 7) !$= "") ? (getWord(%actionStr, 7) SPC getWord(%actionStr, 8) SPC getWord(%actionStr, 9)) : "0 0 0";
            $MP::MyMarble.setAngularVelocity(%spin);
            if (isObject(ClientGroup) && ClientGroup.getCount() > 0) {
                %scl = ClientGroup.getObject(0);
                if (isObject(%scl) && isObject(%scl.player) && %scl.player != $MP::MyMarble) {
                    %scl.player.setTransform(%tp);
                    %scl.player.setVelocity(getWord(%actionStr, 4) !$= "" ? (getWord(%actionStr, 4) SPC getWord(%actionStr, 5) SPC getWord(%actionStr, 6)) : "0 0 0");
                    %scl.player.setAngularVelocity(%spin);
                }
            }
            echo("MLAgent: teleported to " @ %tp @ " by the Python server");
        }
        $AIBridge::LastAction = "";
        %actionStr = "";
    }

    //   "STATS"                        send "STATS|onTime,late,held,delay,tick"
    //                                   back on the socket and reset the
    //                                   fixed-delay counters (probes use it)
    //   "DELAY n"                       set $MLAgent::ActionDelay (ticks)
    //   "RESPAWN"                      force a server-side respawn of the marble
    //   "OOBCLICK"                     the legal quick respawn a human gets by clicking while OOB
    //   "MARK x y z"                   show the navigator's waypoint as a pad (cosmetic)
    //   "GEMRESET"                     drill maps: respawn the gem group if no gem is up
    //   "GEMSET x y z [x y z ...]"     show exactly the hunt gems at these positions (viewing clips)
    //   "CONTACT 1|0"                  append the engine's contact telemetry to each observation
    if (getWord(%actionStr, 0) $= "DYNAMICSLIVE") {
        %on = (getWord(%actionStr, 1) + 0) == 1;
        %ok = isFunction("aiDynamicsProbeAvailable") && $AI::Lockstep && $Server::Hosting && !$MLAgent::Live;
        $MLAgent::DynamicsLive = %on && %ok;
        AIBridge::sendState("DEBUG|dynamics_live|" @ (%ok + 0));
        $AIBridge::LastAction = ""; %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "DYNAMICSWAIT") {
        // Slow local prediction must not trigger the engine's 5s free-run
        // fallback. SpinWait controls busy polling, not this safety timeout.
        %wait = getWord(%actionStr, 1) + 0;
        %ok = isFunction("aiDynamicsProbeAvailable") && $AI::Lockstep && $Server::Hosting
            && !$MLAgent::Live && %wait >= 5000 && %wait <= 600000;
        if (%ok) $AI::WaitTimeoutMs = %wait;
        AIBridge::sendState("DEBUG|dynamics_wait|" @ (%ok + 0) @ "|" @ $AI::WaitTimeoutMs);
        $AIBridge::LastAction = ""; %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "DYNAMICSDETAIL") {
        %ok = false;
        if (isFunction("aiDynamicsDetail"))
            %ok = aiDynamicsDetail(getWord(%actionStr, 1));
        AIBridge::sendState("DEBUG|dynamics_detail|" @ (%ok + 0));
        $AIBridge::LastAction = "";
        %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "DYNAMICSRECORD") {
        %ok = false;
        if (isObject($MP::MyMarble) && isFunction("aiDynamicsProbeAvailable"))
            %ok = $MP::MyMarble.aiRecordDynamics(getWord(%actionStr, 1));
        AIBridge::sendState("DEBUG|dynamics_record|" @ (%ok + 0));
        $AIBridge::LastAction = "";
        %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "DYNAMICSSTATE") {
        %ok = false;
        if (isObject($MP::MyMarble) && isFunction("aiDynamicsProbeAvailable"))
            %ok = $MP::MyMarble.aiWriteDynamicsState(getWord(%actionStr, 1));
        AIBridge::sendState("DEBUG|dynamics_state|" @ (%ok + 0));
        $AIBridge::LastAction = "";
        %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "GEOMETRYEXPORT") {
        // Read-only map instrumentation, supplied by the separate geometry probe executable.
        %ok = false;
        if (isFunction("aiExportCollisionGeometry"))
            %ok = aiExportCollisionGeometry(trim(getSubStr(%actionStr, 15, strlen(%actionStr))), true);
        AIBridge::sendState("DEBUG|geometry_export|" @ (%ok + 0));
        $AIBridge::LastAction = "";
        %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "GEOMETRYSWEEPS") {
        %ok = false;
        if (isObject($MP::MyMarble) && isFunction("aiExportCollisionGeometry"))
            %ok = $MP::MyMarble.aiCheckGeometrySweeps(getWord(%actionStr, 1), getWord(%actionStr, 2), getWord(%actionStr, 3));
        AIBridge::sendState("DEBUG|geometry_sweeps|" @ %ok);
        $AIBridge::LastAction = "";
        %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "GEOMETRYRAYS") {
        %ok = false;
        if (isFunction("aiCheckGeometryRays"))
            %ok = aiCheckGeometryRays(getWord(%actionStr, 1), getWord(%actionStr, 2), true);
        AIBridge::sendState("DEBUG|geometry_rays|" @ (%ok + 0));
        $AIBridge::LastAction = "";
        %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "GAMERULES") {
        // Local training/evaluation host only. The preference persists across round resets.
        $MLAgent::Competitive = getWord(%actionStr, 1) + 0;
        $MPPref::Server::CompetitiveMode = ($MLAgent::Competitive == 1);
        AIBridge::sendState("RULES|" @ ($MPPref::Server::CompetitiveMode + 0));
        $AIBridge::LastAction = "";
        %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "QUICKRESPAWN") {
        // Same server command as the human key. Never bypass competitive-mode/cooldown gates.
        %accepted = false;
        if (isObject(ClientGroup) && ClientGroup.getCount() == 1) {
            %cl = ClientGroup.getObject(0);
            if (!$Game::Finished && $Game::State !$= "End" &&
                $MPPref::AllowQuickRespawn && !$MPPref::Server::CompetitiveMode &&
                %cl.canQuickRespawn && !%cl.isOOB && isObject(%cl.player)) {
                serverCmdQuickRespawn(%cl);
                %accepted = true;
            }
        }
        // 2026-10-09 20:30: the 1x review's rescues were refused (RESCUE|0) with no reason visible: report every gate
        %why = "";
        if (!%accepted && isObject(ClientGroup) && ClientGroup.getCount() == 1) {
            %cl = ClientGroup.getObject(0);
            %why = "finished=" @ ($Game::Finished + 0) @ ",state=" @ $Game::State @ ",allow=" @ ($MPPref::AllowQuickRespawn + 0)
                 @ ",comp=" @ ($MPPref::Server::CompetitiveMode + 0) @ ",can=" @ (%cl.canQuickRespawn + 0)
                 @ ",oob=" @ (%cl.isOOB + 0) @ ",player=" @ (isObject(%cl.player) + 0) @ ",clients=" @ ClientGroup.getCount();
        } else if (!%accepted) {
            %why = "clients=" @ (isObject(ClientGroup) ? ClientGroup.getCount() : -1);
        }
        AIBridge::sendState("RESCUE|" @ (%accepted + 0) @ (%why $= "" ? "" : "|" @ %why));
        $AIBridge::LastAction = "";
        %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "STATS") {
        AIBridge::sendState("STATS|" @ $AIBridge::DelayedReplies @ "," @ $AIBridge::LateReplies @ ","
                            @ $AIBridge::HeldTicks @ "," @ $MLAgent::ActionDelay @ "," @ $MLAgent::Tick);
        $AIBridge::DelayedReplies = 0; $AIBridge::LateReplies = 0; $AIBridge::HeldTicks = 0;
        $AIBridge::LastAction = "";
        %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "INFO") {
        // "INFO" -> "INFO|<mission file>|<round ms>|<time scale>" on the socket
        // (the navigator trainer picks the terrain map from the mission file)
        %mf = isObject(MissionInfo) && MissionInfo.file !$= "" ? MissionInfo.file : $Server::MissionFile;
        AIBridge::sendState("INFO|" @ fileBase(%mf) @ "|" @ (isObject(MissionInfo) ? MissionInfo.time : 0) @ "|" @ getTimeScale());
        $AIBridge::LastAction = "";
        %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "RESPAWN") {
        // Force a respawn on the (listen) server: after some falls the game's own
        // OOB respawn never comes and TELEPORT is ignored while the marble is in
        // the OOB state (seen 2026-09-17 on the flat training map).
        if (isObject(ClientGroup) && ClientGroup.getCount() > 0) {
            %cl = ClientGroup.getObject(0);
            if (isObject(%cl) && isObject(%cl.player)) {
                // respawnPlayer() refuses ("Spawning blocked") for 300 ms after any
                // respawn; clear that and the OOB respawn still scheduled by the game so
                // it cannot yank the marble back to the spawn during the next segment.
                cancel(%cl.respawnSchedule);
                %cl.unblockSpawning();
                %cl.player.setOOB(false);
                %cl.isOOB = false;
                %before = %cl.player.getPosition();
                %cl.respawnPlayer();
                echo("MLAgent: forced respawn by the Python server: server marble " @ %cl.player @ " " @ %before
                     @ " -> " @ %cl.player.getPosition() @ "; client marble " @ $MP::MyMarble @ " " @ $MP::MyMarble.getPosition()
                     @ "; blocked " @ %cl.spawningBlocked @ " state " @ $Game::State);
            }
        }
        $AIBridge::LastAction = "";
        %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "OOBCLICK") {
        // Explicit recovery owns this fall. A delayed legacy quick-respawn key
        // could otherwise arrive after the click and cause a second spawn.
        cancel($MLAgent::OOBRespawnSchedule);
        $MLAgent::OOBRespawnSchedule = "";
        // THE LEGAL QUICK RESPAWN. A human who falls out of bounds clicks the left mouse as soon
        // as the "Out of Bounds" text appears and comes straight back, instead of waiting out the
        // game's automatic respawn. Their click runs
        //     input_mouseFire -> commandToServer('MouseFire') -> serverCmdMouseFire
        //       -> MPOutofBounds() -> if (%client.isOOB) %client.respawnFromOOB()
        // (server/scripts/mp/server.cs:144). This reproduces exactly that, and nothing else.
        //
        // WHY THE isOOB GATE IS THE WHOLE POINT. In GameConnection::outOfBounds
        // (server/scripts/game.cs) three things happen in ONE synchronous function, in order:
        //     %this.isOOB = true;                              // source comment: "used for OOB Click"
        //     %this.setMessage("outOfBounds", 2000);           // the on-screen text
        //     %this.schedule(2500, respawnFromOOB);            // the automatic respawn
        // so isOOB turns true on the same tick the text appears. Gating on it is EXACTLY the gate
        // a human's click passes, not an approximation, and it cannot fire earlier than a human
        // could legally click because the flag is false until that function runs. The operator's
        // requirement (2026-09-21) was that training must never use a respawn a real competitive
        // Hunt game would refuse.
        //
        // This is NOT the same as the RESPAWN control above, which force-clears isOOB and
        // respawns unconditionally. That one is a stuck-marble fallback and is not legal play.
        // It is also not serverCmdQuickRespawn (the respawn KEY), which the game explicitly
        // blocks in competitive Hunt: (!$MPPref::Server::CompetitiveMode || !$Game::isMode["hunt"]).
        // The mouse OOB path carries no such check, which is why it is the allowed one.
        //
        // MEASURED WORTH, KOTM 2 rounds 2026-09-21: 4.5 falls a round, dead time per fall is
        // bimodal at 0.83 s and 3.26 s, and the 2.43 s gap between the clusters IS the 2500 ms
        // schedule. Recovering it is ~7.3 s a round, 4.0 % of a 3.02 min round, ~3 gems.
        if (isObject(ClientGroup) && ClientGroup.getCount() > 0) {
            %cl = ClientGroup.getObject(0);
            if (isObject(%cl) && %cl.isOOB) {
                %cl.respawnFromOOB();
                $MLAgent::OOBClicks ++;
            }
        }
        $AIBridge::LastAction = "";
        %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "MARK") {
        // "MARK x y z": show the navigator's current waypoint as a start pad (cosmetic,
        // for watching training). Server-side object in the listen server; recreated
        // after every level restart.
        %mx = getWord(%actionStr, 1); %my = getWord(%actionStr, 2); %mz = getWord(%actionStr, 3);
        if (%mx $= "off") {
            // "MARK off": hide the marker. No gem on the map means nothing is drawn anywhere,
            // because a waypoint may only ever be shown inside a gem (user rule 2026-09-20).
            if (isObject($MLAgent::Marker))
                $MLAgent::Marker.hide(true);
        } else {
            if (!isObject($MLAgent::Marker)) {
                // a real black gem item (registered datablock), same size as the map's gems;
                // Gem::onPickup (server/scripts/gems.cs) ignores items flagged aiMarker
                $MLAgent::Marker = new Item() {
                    dataBlock = "AIMarkerGem";       // black gem look, className AIMarker (gems.cs)
                    position = %mx SPC %my SPC %mz;      // EXACTLY the waypoint: no cosmetic lift
                    rotation = "1 0 0 0";
                    scale = "1 1 1";
                    collideable = "0";
                    static = "1";
                    rotate = "1";
                    aiMarker = "1";
                };
                if (isObject(MissionGroup))
                    MissionGroup.add($MLAgent::Marker);
                echo("MLAgent: waypoint marker " @ $MLAgent::Marker @ " created at " @ %mx SPC %my SPC %mz);
            } else {
                $MLAgent::Marker.setTransform(%mx SPC %my SPC %mz SPC "1 0 0 0");
            }
            $MLAgent::Marker.hide(false);         // in case anything hid it
        }
        $AIBridge::LastAction = "";
        %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "DEBUG") {
        // "DEBUG" -> frame diagnostics on the socket: client marble yaw vs server marble yaw,
        // $cameraYaw, $mvYaw, gravity, ids (used when the trainer detects a flipped frame)
        %cl = (isObject(ClientGroup) && ClientGroup.getCount() > 0) ? ClientGroup.getObject(0) : 0;
        %sp = (isObject(%cl) && isObject(%cl.player)) ? %cl.player : 0;
        %d = "DEBUG|client=" @ $MP::MyMarble @ "|clientYaw=" @ (isObject($MP::MyMarble) ? $MP::MyMarble.getCameraYaw() : "?")
           @ "|server=" @ %sp @ "|serverYaw=" @ (isObject(%sp) ? %sp.getCameraYaw() : "?")
           @ "|cameraYaw=" @ $cameraYaw @ "|mvYaw=" @ $mvYaw
           @ "|clientPos=" @ (isObject($MP::MyMarble) ? $MP::MyMarble.getPosition() : "?")
           @ "|serverPos=" @ (isObject(%sp) ? %sp.getPosition() : "?")
           @ "|control=" @ (isObject(ServerConnection) ? ServerConnection.getControlObject() : "?")
           @ "|gravRot=" @ $Game::GravityRot @ "|oob=" @ (isObject(%cl) ? %cl.isOOB : "?")
           // 2026-09-26 (physics plan): spin and velocity of both marble objects
           @ "|clientOmega=" @ (isObject($MP::MyMarble) ? $MP::MyMarble.getAngularVelocity() : "?")
           @ "|serverOmega=" @ (isObject(%sp) ? %sp.getAngularVelocity() : "?")
           @ "|clientVel=" @ (isObject($MP::MyMarble) ? $MP::MyMarble.getVelocity() : "?")
           @ "|serverVel=" @ (isObject(%sp) ? %sp.getVelocity() : "?")
           @ "|respawns=" @ (isObject(%cl) ? %cl.respawns : "?")
           @ "|canQuickRespawn=" @ (isObject(%cl) ? (%cl.canQuickRespawn + 0) : "?")
           @ "|automaticOOBKeyRequests=" @ ($MLAgent::AutomaticOOBKeyRequests + 0)
           @ "|pendingOOBRespawn=" @ (isEventPending($MLAgent::OOBRespawnSchedule) + 0);
        echo("MLAgent: DEBUG requested -> " @ %d);
        AIBridge::sendState(%d);
        $AIBridge::LastAction = "";
        %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "RADIUS") {
        // "RADIUS" (2026-10-02, POWERUP_PLAN phase 2, read-only): the marble's collision radius and powerup
        // state as a DEBUG line, for the mega marble measurements
        %pl = (isObject(ClientGroup) && ClientGroup.getCount() > 0) ? ClientGroup.getObject(0).player : -1;
        AIBridge::sendState("DEBUG|radius=" @ $MP::MyMarble.getCollisionRadius()
            @ "|mega=" @ (isObject(%pl) ? (%pl.megaMarble ? 1 : 0) : -1)
            @ "|camyaw=" @ $MP::MyMarble.getCameraYaw()
            @ "|srvyaw=" @ (isObject(%pl) ? %pl.getCameraYaw() : -99)
            @ "|globalyaw=" @ $cameraYaw @ "|mvyaw=" @ $mvYaw
            @ "|blast=" @ $MP::BlastValue @ "|special=" @ ($MP::SpecialBlast ? 1 : 0)
            @ "|held=" @ ((isObject(%pl) && isObject(%pl.powerUpData)) ? %pl.powerUpData.getName() : "none")
            @ "|act=" @ (isObject(%pl) ? (%pl.powerupActive[1] + 0) @ (%pl.powerupActive[2] + 0) @ (%pl.powerupActive[3] + 0) @ (%pl.powerupActive[4] + 0) @ (%pl.powerupActive[5] + 0) @ (%pl.powerupActive[6] + 0) : "")
            @ "|sched=" @ (isObject(%pl) ? (isEventPending(%pl.powerupSchedule[1]) ? 1 : 0) @ (isEventPending(%pl.powerupSchedule[2]) ? 1 : 0) @ (isEventPending(%pl.powerupSchedule[3]) ? 1 : 0) @ (isEventPending(%pl.powerupSchedule[4]) ? 1 : 0) @ (isEventPending(%pl.powerupSchedule[5]) ? 1 : 0) @ (isEventPending(%pl.powerupSchedule[6]) ? 1 : 0) : ""));
        $AIBridge::LastAction = "";
        %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "GIVEPOW") {
        // "GIVEPOW <ItemDatablock>|none" (2026-10-04, log 40.27): the Super Speed curriculum's Stage 2 drills start
        // with the powerup held as if just picked up: the server's own pickup path (Marble::setPowerUp sets
        // powerUpData, the engine id the use key fires and the client's HUD) plus the client prediction that the mp
        // item pickup also sets; "none" clears both
        %pl = (isObject(ClientGroup) && ClientGroup.getCount() > 0) ? ClientGroup.getObject(0).player : -1;
        %db = getWord(%actionStr, 1);
        if (isObject(%pl)) {
            if (%db !$= "none" && isObject(%db)) {
                %pl.setPowerUp(%db.getId(), true, 0);
                if (isObject($MP::MyMarble))
                    $MP::MyMarble._setPowerUp(%db.getId(), true, 0);
            } else {
                %pl.powerUpData = "";
                %pl.heldPowerup = "";
                %pl.setPowerUpId(0, true);
                if (isObject($MP::MyMarble))
                    $MP::MyMarble._setPowerUp("", true, 0);
            }
        }
        AIBridge::sendState("DEBUG|givepow=" @ %db @ "|held=" @ ((isObject(%pl) && isObject(%pl.powerUpData)) ? %pl.powerUpData.getName() : "none"));
        $AIBridge::LastAction = "";
        %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "YAWSET") {
        // "YAWSET yaw mode" (2026-10-02, diagnostic): mode 0 = client marble setCameraYaw, 1 = server marble
        // setCameraYaw, 2 = $mvYaw delta (the move's yaw), 3 = all three; RADIUS reads the yaws back
        %y = getWord(%actionStr, 1) + 0; %mode = getWord(%actionStr, 2) + 0;
        %pl = (isObject(ClientGroup) && ClientGroup.getCount() > 0) ? ClientGroup.getObject(0).player : -1;
        if (%mode == 0 || %mode == 3) { $MP::MyMarble.setCameraYaw(%y); $cameraYaw = %y; }
        if ((%mode == 1 || %mode == 3) && isObject(%pl)) %pl.setCameraYaw(%y);
        if (%mode == 2 || %mode == 3) { $MLAgent::YawDelta = %y - $MP::MyMarble.getCameraYaw(); }
        $AIBridge::LastAction = "";
        %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "MARBLES") {
        // "MARBLES" (2026-09-29, diagnostic, read-only): every Marble object on the server (MissionCleanup,
        // MissionGroup) and on the client (ServerConnection ghosts), as a DEBUG line:
        // DEBUG|server=id:pos:client;...|client=id:pos;...|mine=<$MP::MyMarble>|player=<client 0's player>
        %s = "";
        for (%g = 0; %g < 2; %g ++) {
            %grp = getWord("MissionCleanup MissionGroup", %g);
            if (isObject(%grp)) {
                for (%i = 0; %i < %grp.getCount(); %i ++) {
                    %o = %grp.getObject(%i);
                    if (%o.getClassName() $= "Marble")
                        %s = %s @ %o @ ":" @ %o.getPosition() @ ":" @ %o.client @ ";";
                }
            }
        }
        %c = "";
        if (isObject(ServerConnection)) {
            for (%i = 0; %i < ServerConnection.getCount(); %i ++) {
                %o = ServerConnection.getObject(%i);
                if (%o.getClassName() $= "Marble")
                    %c = %c @ %o @ ":" @ %o.getPosition() @ ";";
            }
        }
        %cl = (isObject(ClientGroup) && ClientGroup.getCount() > 0) ? ClientGroup.getObject(0) : 0;
        AIBridge::sendState("DEBUG|server=" @ %s @ "|client=" @ %c @ "|mine=" @ $MP::MyMarble
            @ "|player=" @ (isObject(%cl) ? %cl.player : "?") @ "|clients=" @ (isObject(ClientGroup) ? ClientGroup.getCount() : 0));
        $AIBridge::LastAction = "";
        %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "DELAY") {
        $MLAgent::ActionDelay = getWord(%actionStr, 1) + 0;
        echo("MLAgent: action delay set to " @ $MLAgent::ActionDelay @ " ticks by the Python server");
        $AIBridge::LastAction = "";
        %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "HUNTSEEDTEST") {
        // Explicit owned diagnostic only; restore the original RNG state.
        %savedSeed = getRandomSeed();
        %rawSeed = getWord(%actionStr, 1);
        %numericSeed = %rawSeed + 0;
        setRandomSeed(%numericSeed); %legacySeed = getRandomSeed();
        setRandomSeed(%rawSeed); %exactSeed = getRandomSeed();
        setRandomSeed(%savedSeed);
        AIBridge::sendState("DEBUG|hunt_seed_test|1|" @ %rawSeed @ "|" @ %numericSeed
            @ "|" @ %legacySeed @ "|" @ %exactSeed);
        $AIBridge::LastAction = "";
        %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "GEMRESET") {
        // "GEMRESET" (2026-09-27, jump physics P0 drills): if no hunt gem is spawned, spawn the gem group
        // again. The game respawns a group EXCLUDING the gem just collected, so a one-gem drill map
        // (kotmjump_p0) would stay empty after its first pickup. Does nothing while a gem is up.
        if ($Hunt::CurrentGemCount <= 0)
            spawnHuntGemGroup();
        $AIBridge::LastAction = "";
        %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "GEMSET") {
        // "GEMSET x y z [x y z ...]" (2026-10-16, stuck-spot videos): hide every hunt gem, then show the gem placed
        // nearest each given position (within 0.3 u), as a recorded round had them up. No new group is triggered.
        hideGems();
        makeGemGroup(MissionGroup, true);
        makeGemGroup(MissionCleanup);
        %n = getWordCount(%actionStr);
        %found = 0;
        for (%w = 1; %w + 2 < %n; %w += 3) {
            %p = getWord(%actionStr, %w) SPC getWord(%actionStr, %w + 1) SPC getWord(%actionStr, %w + 2);
            %best = -1;
            %bestD = 0.3;
            for (%i = 0; %i < $GemsCount; %i ++) {
                %d = VectorDist(%p, $Gems[%i].getPosition());
                if (%d < %bestD) {
                    %bestD = %d;
                    %best = $Gems[%i];
                }
            }
            if (isObject(%best) && spawnGem(%best))
                %found ++;
        }
        commandToAll('UpdateItems');
        if (isObject(SpawnedSet)) {
            commandToAll('HuntGemSpawn', SpawnedSet.getCount());
            for (%i = 0; %i < SpawnedSet.getCount(); %i ++)
                SpawnedSet.getObject(%i).setSync("gemSpawnSync");
        }
        commandToAll('RadarBuildSearch');
        AIBridge::sendState("DEBUG|gemset=" @ %found @ "|asked=" @ mFloor((%n - 1) / 3));
        $AIBridge::LastAction = "";
        %actionStr = "";
    } else if (getWord(%actionStr, 0) $= "CONTACT") {
        // "CONTACT 1|0" (2026-09-27, jump physics stage 3): append the engine's contact telemetry
        // (Marble::getContactTelemetry, 13 numbers) after the 38 observation numbers. Off by default.
        $AIObserver::ContactTelemetry = getWord(%actionStr, 1) + 0;
        if ($AIObserver::ContactTelemetry && isObject($MP::MyMarble))
            $MP::MyMarble.getContactTelemetry();          // start the first summary clean
        $AIBridge::LastAction = "";
        %actionStr = "";
    }

    // Recording handshake: record_demos.py answers every message with "RECORD".
    // The first time we see it, switch into recording mode ourselves (you
    // control the marble at 1x, observations pinned to the fixed frame, your
    // inputs appended to each message). No console command needed. If a
    // numeric action shows up instead, the trainer is connected: switch back.
    if (%actionStr $= "RECORD") {
        if (!$MLAgent::RecordMode)
            MLAgent::enableRecording();
    } else if ($MLAgent::RecordMode && %actionStr !$= "" && strPos(%actionStr, ",") != -1) {
        MLAgent::disableRecording();
    }

    // 7. Parse and execute action (skip in diagnostic mode — player controls marble)
    if (%actionStr !$= "" && !$MLAgent::DiagnosticMode) {
        MLAgent::executeAction(%actionStr);
    }

    // 8. Clean up observation object
    %obs.delete();

    // Increment step counter
    $MLAgent::StepCount++;

    // 9. If done, reset for next episode (game will restart automatically in Hunt mode)
    if (%done) {
        MLAgent::resetEpisode();
    }

    // 10. Schedule next update
    $MLAgent::UpdateSchedule = schedule($MLAgent::UpdateInterval, 0, "MLAgent::update", $MLAgent::LoopGen);
}

//------------------------------------------------------------------------------
// Episode Done Check
//------------------------------------------------------------------------------

function MLAgent::checkDone() {
    // Episode ends when:

    // 1. Time runs out (Hunt mode: currentTime counts UP from 0)
    //    The dead-zone guard in update() prevents observations before the timer
    //    starts, so we only need a small safety margin (10 steps) here.
    //    Only once the clock has started (2026-09-26): during the pre-spin countdown the clock shows the
    //    full round length, which this test would otherwise read as "time is up" every step.
    if (isObject(MissionInfo) && MissionInfo.time > 0) {
        if ($MLAgent::TimerStarted && PlayGui.currentTime >= MissionInfo.time && $MLAgent::StepCount > 10) {
            return 1;
        }
    }

    // 2. Hard step-count cap — backup if the time check fails.
    //    Actual 5-min round at 3x takes ~11,873 steps (not 6,250 as originally estimated).
    //    15,000 gives a comfortable buffer above that.
    if ($MLAgent::StepCount >= 15000) {
        echo("MLAgent: Hit max step cap (15000), forcing episode end");
        return 1;
    }

    // 3. All gems collected — REMOVED for Hunt mode.
    //    In Hunt, PlayGui.gemCount is cumulative points scored (never resets mid-round)
    //    while PlayGui.maxGems is the number of gem slots on the map (~7).
    //    Once score >= 7, this was permanently true, creating an 11-step episode
    //    flood (StepCount > 10 guard = 11 steps, then done=1 fires every time).
    //    Timer expiry + 7000-step cap are sufficient episode boundaries.

    return 0;
}

//------------------------------------------------------------------------------
// Episode Reset
//------------------------------------------------------------------------------

// True while the round is in its Ready/Set countdown with the marble really on its pad (2026-09-26).
// $Game::State is "start" on the server side of a hosted game and cycles start/Ready/set on the client
// side ($= is case-insensitive). Right after restartLevel the state is already "start" while the client's
// marble can still be the old one at its end-of-round position (or at the origin), so the countdown only
// counts after COUNTDOWN_SETTLE consecutive update ticks in it (~100 ms; the Start state alone lasts 500 ms).
$MLAgent::CountdownSettle = 6;
$MLAgent::CountdownTicks = 0;
function MLAgent::inCountdown() {
    %s = $Game::State;
    if (!(%s $= "start" || %s $= "ready" || %s $= "set") || !isObject($MP::MyMarble)
            || VectorLen($MP::MyMarble.getPosition()) < 0.01) {
        $MLAgent::CountdownTicks = 0;
        return false;
    }
    $MLAgent::CountdownTicks++;
    return $MLAgent::CountdownTicks > $MLAgent::CountdownSettle;
}

function MLAgent::resetEpisode() {
    $MLAgent::StepCount = 0;
    $MLAgent::EpisodeStartTime = getRealTime();
    // Sync to current score, not 0 — within a Hunt round the score accumulates,
    // so resetting to 0 would cause a false gem-collection reward on the next step
    // equal to however many gems were already collected this round.
    $MLAgent::LastGemScore = PlayGui.gemCount;
    $MLAgent::WasOOB = false;
    $MLAgent::TimerStarted = false;
}

//------------------------------------------------------------------------------
// Action Execution
//------------------------------------------------------------------------------

function MLAgent::executeAction(%actionStr) {
    // Parse comma-separated action: "fwd,back,left,right,jump,camYaw[,usePowerup]"
    // Movement: continuous floats [0.0, 1.0]. Jump: 0 or 1. CamYaw: radians (optional).
    // usePowerup (optional, 7th): 0 or 1, drives the use-powerup trigger.
    %words = strreplace(%actionStr, ",", " ");
    %forward = getWord(%words, 0);
    %backward = getWord(%words, 1);
    %left = getWord(%words, 2);
    %right = getWord(%words, 3);
    %jump = getWord(%words, 4);
    %camYaw = getWord(%words, 5);
    %usePow = getWord(%words, 6);
    // 2026-10-02 (POWERUP_PLAN phase 1): word 8 = the camera yaw to fire the held powerup along (Super Speed is
    // directional: the engine boosts along the marble's camera yaw, log 28.57), applied on the use tick in place
    // of the steering yaw; word 9 = fire the REGULAR blast (the meter) this tick. A tick's word is "t<n>" and is
    // skipped by getWord on these positions only when present, so the words are read by position, not by count.
    %powYaw = getWord(%words, 7);
    %useBlast = getWord(%words, 8);
    if (strpos(%powYaw, "t") == 0) %powYaw = "";
    if (strpos(%useBlast, "t") == 0) %useBlast = "";
    // Measured 2026-10-02 (powdrill aimlag): the use key fires two decisions after it is sent, like the jump key,
    // and Super Speed boosts along the camera yaw AT THE FIRE TICK. So the powerup yaw is latched for
    // $MLAgent::PowYawHoldTicks ticks from the use and overrides the steering yaw meanwhile; the steering itself
    // keeps working because the F/B/L/R rotation below uses the marble's current camera yaw.
    if ((%usePow + 0) == 1 && %powYaw !$= "") {
        $MLAgent::PowYaw = %powYaw + 0;
        $MLAgent::PowYawHold = $MLAgent::PowYawHoldTicks;
    }
    if ($MLAgent::SSYawFix && !$MLAgent::Live && $MLAgent::PowYawHold > 0) {
        %ssPlayer = (isObject(ClientGroup) && ClientGroup.getCount() > 0) ? ClientGroup.getObject(0).player : -1;
        if (isObject(%ssPlayer) && (!isObject(%ssPlayer.powerUpData) || AIObserver::powerupType(%ssPlayer.powerUpData) != 2)) {
            // The kick has already consumed the item. Normal steering may choose its
            // own camera diagonal again; a fixed reply count is not a physics timer.
            $MLAgent::PowYawHold = 0;
            $MLAgent::SSYawReleases++;
            AIBridge::sendState("DEBUG|ssyawfix=1|ssyawreleases=" @ $MLAgent::SSYawReleases @ "|ssyawscales=" @ $MLAgent::SSYawScales);
        }
    }
    %ssYawActive = $MLAgent::PowYawHold > 0;
    if ($MLAgent::PowYawHold > 0) {
        %camYaw = $MLAgent::PowYaw;
        $MLAgent::PowYawHold--;
    }
    // The engine's use trigger only fires its own powerups (doPowerUp ids 1-5: marble.cc processMove); the Mega
    // Marble (id 6) is script-driven and in play goes through the mouse click's server command. Send that command
    // once per use for it (measured 2026-10-02: the trigger alone left the mega held and unused).
    if ((%usePow + 0) == 1 && !$MLAgent::PowUseSent) {
        %pl = (isObject(ClientGroup) && ClientGroup.getCount() > 0) ? ClientGroup.getObject(0).player : -1;
        if (isObject(%pl) && isObject(%pl.powerUpData) && (%pl.powerUpData.powerUpId + 0) == 6)
            commandToServer('UsePowerup');
        // 2026-10-06 (log 40.63): a client that JOINED a lobby has no server player here. Mega from the server's
        // SetPowerUp record goes through the same server command (serverCmdUsePowerup uses the caller's own player).
        else if (!isObject(%pl) && $MLAgent::Live && !$MP::FastPowerups && isObject($MP::MyMarble)
                 && ($MP::MyMarble.powerUpId + 0) == 6)
            commandToServer('UsePowerup');
        // In a lobby, also do what a human click does (input_mouseFire, client/scripts/default.bind.cs): with fast
        // (client-sided) powerups the client uses its own pickup record and tells the server; otherwise a no-op.
        if ($MLAgent::Live && isObject($MP::MyMarble))
            $MP::MyMarble._mouseFire();
        $MLAgent::PowUseSent = true;
    } else if ((%usePow + 0) != 1) {
        $MLAgent::PowUseSent = false;
    }

    // If a camera yaw was provided, set it (must use setMarbleCamYaw to keep
    // both $cameraYaw and $MP::MyMarble camera in sync — observer reads $cameraYaw
    // while engine applies movement relative to marble's internal camera).
    // Also zero $mvYaw — the engine applies this as a per-tick delta to the
    // marble's camera, so any residual from mouse input causes drift.
    if ((%useBlast + 0) == 1) {
        input_useBlast(1);          // performs the blast at once when the meter allows (client/scripts/blast.cs)
        input_useBlast(0);
    }
    if (%camYaw !$= "") {
        setMarbleCamYaw(%camYaw + 0);
        $mvYaw = 0;
        if ($MLAgent::YawDelta !$= "") {          // YAWSET mode 2 diagnostic: one tick of move yaw delta
            $mvYaw = $MLAgent::YawDelta; $MLAgent::YawDelta = "";
        }
        $mvYawLeftSpeed = 0;
        $mvYawRightSpeed = 0;
    }

    // World frame -> camera frame (2026-09-14). The command (F/B/L/R) is a
    // direction in the observation frame, which is the world frame
    // ($AIObserver::ForceYaw = 0). The engine applies F/B/L/R relative to the
    // marble's camera, whose yaw comes from the spawn trigger's rotation, so
    // rotate the commanded vector into the camera frame with the observer's
    // convention: right = (cos yaw, -sin yaw), forward = (sin yaw, cos yaw).
    // (The same inverse the demo recorder uses to turn key presses into world
    // directions, which the acceleration check on the recordings confirmed.)
    if ($AIObserver::ForceYaw !$= "" && isObject($MP::MyMarble)) {
        %wx = (%right + 0) - (%left + 0);
        %wy = (%forward + 0) - (%backward + 0);
        %yaw = $MP::MyMarble.getCameraYaw() + 0;
        %cx = %wx * mCos(%yaw) - %wy * mSin(%yaw);
        %cy = %wx * mSin(%yaw) + %wy * mCos(%yaw);
        if ($MLAgent::SSYawFix && !$MLAgent::Live && %ssYawActive) {
            // The powerup owns yaw temporarily, so the requested world direction
            // need not land on a camera diagonal. Uniform scaling preserves its
            // direction when either camera axis would exceed the engine's cap.
            %ssScale = mMax(1, mMax(mAbs(%cx), mAbs(%cy)));
            if (%ssScale > 1.000001) $MLAgent::SSYawScales++;
            %cx /= %ssScale;
            %cy /= %ssScale;
        }
        %right = (%cx > 0) ? %cx : 0;
        %left = (%cx < 0) ? -%cx : 0;
        %forward = (%cy > 0) ? %cy : 0;
        %backward = (%cy < 0) ? -%cy : 0;
    }

    // Execute via analog input (accepts float values 0.0-1.0)
    // Jump is binary (0 or 1) via $mvTriggerCount0
    AIAgent::setCustomAction(%left, %right, %forward, %backward, %jump + 0, %usePow + 0);
}

//------------------------------------------------------------------------------
// OOB Hook - called when marble goes out of bounds
//------------------------------------------------------------------------------

function MLAgent::onOOB() {
    if ($MLAgent::Enabled) {
        // Save edge position before respawn so OOB penalty is associated
        // with the edge, not the spawn point.
        if (isObject($MP::MyMarble)) {
            %pos = $MP::MyMarble.getPosition();
            $MLAgent::OOBPosX = getWord(%pos, 0);
            $MLAgent::OOBPosY = getWord(%pos, 1);
            $MLAgent::OOBPosZ = getWord(%pos, 2);
        }

        $MLAgent::WasOOB = true;

        // Delay respawn by 2 update intervals so the next update() fires
        // while the marble is still at the edge position.
        cancel($MLAgent::OOBRespawnSchedule);
        $MLAgent::OOBRespawnSchedule = "";
        // A connected Python controller owns recovery through OOBCLICK. The
        // legacy key can win a timer race before that reply is applied, so
        // cancellation alone is insufficient. The game's own automatic OOB
        // respawn remains available if the controller does not click.
        if (!$AIBridge::Connected)
            $MLAgent::OOBRespawnSchedule = schedule($MLAgent::UpdateInterval * 2, 0, "MLAgent::triggerQuickRespawn");
    }
}

function MLAgent::triggerQuickRespawn() {
    // Legacy automatic retry uses the respawn KEY, not the OOB mouse click.
    // Explicit bridge OOBCLICK cancels this callback. A late callback must not
    // press a new key after the listen-server player has already recovered.
    $MLAgent::OOBRespawnSchedule = "";
    if ($MLAgent::Enabled && !$AIBridge::Connected && isObject($MP::MyMarble)) {
        if (isObject(ClientGroup) && ClientGroup.getCount() > 0) {
            %cl = ClientGroup.getObject(0);
            if (!isObject(%cl) || !%cl.isOOB) return;
        }
        $MLAgent::AutomaticOOBKeyRequests++;
        commandToServer('QuickRespawn');

        // Restore time scale after respawn (respawn resets it)
        // Small delay to let respawn complete
        schedule(50, 0, "MLAgent::restoreTimeScale");
    }
}

function MLAgent::restoreTimeScale() {
    // Never touch the time scale while a human is playing (diagnostic/recording).
    if ($MLAgent::Enabled && !$MLAgent::DiagnosticMode) {
        setTimeScale($MLAgent::TrainingSpeed);
    }
}

//------------------------------------------------------------------------------
// Game Lifecycle Hooks
//------------------------------------------------------------------------------

function MLAgent::onGameStart() {
    // Called when entering a Hunt mode game
    // Any hunt round, single-player (Play > Hunt > map) or multiplayer host:
    // the offline path is what automated tests use (2026-09-16).
    if (!$MLAgent::AutoStart || !$Game::isMode["hunt"])
        return;

    $MPPref::AllowQuickRespawn = true;
    $MP::AllowQuickRespawn = true;
    $MPPref::Server::CompetitiveMode = ($MLAgent::Competitive == 1);
    // Offline Hunt omits the multiplayer onClientEnterGame initialization. Match the
    // initial human permission; serverCmdQuickRespawn still owns every subsequent cooldown.
    if ($Server::ServerType $= "SinglePlayer" && isObject(ClientGroup)) {
        for (%i = 0; %i < ClientGroup.getCount(); %i++)
            ClientGroup.getObject(%i).setQuickRespawnStatus(true);
    }
    $MLAgent::ClearedGroups = 0;
    $pref::Video::disableVerticalSync = true;

    echo("MLAgent: Game started, waiting for GO!");
    $MLAgent::ReadyToStart = true;
    // PRE-SPIN (2026-09-26): connect NOW, not 100 ms after GO, so the agent plays the Ready/Set countdown
    // (see update()) and Python's view settings are in force before the countdown starts. start() is
    // idempotent, so the GO hook below finds it already running. Recording keeps starting at GO.
    if (!$MLAgent::DiagnosticMode)
        MLAgent::start();
}

function MLAgent::onTimerStart() {
    // Called when "GO!" appears and timer starts
    if (!$MLAgent::AutoStart || !$MLAgent::ReadyToStart)
        return;

    $MLAgent::ReadyToStart = false;
    echo("MLAgent: GO! Starting ML agent...");

    schedule(100, 0, "MLAgent::start");
}

function MLAgent::onGameEnd() {
    if ($AIBridge::DelayedMode) {
        echo("MLAgent: action delay " @ $MLAgent::ActionDelay @ " ticks: " @ $AIBridge::DelayedReplies
             @ " replies on time, " @ $AIBridge::LateReplies @ " late, " @ $AIBridge::HeldTicks @ " ticks held");
        $AIBridge::DelayedReplies = 0; $AIBridge::LateReplies = 0; $AIBridge::HeldTicks = 0;
    }
    // Send game-end signal with the TOTAL gems collected this entire game.
    // Uses GameStartGemScore (set at round start, never reset by resetEpisode)
    // so the Python side gets the accurate full-game gem count.
    // The gem_delta field is repurposed here: negative = total game gems signal.
    // Protocol: []|<neg_total_game_gems>|0|1
    if ($MLAgent::Enabled && $AIBridge::Connected) {
        %totalGameGems = PlayGui.gemCount - $MLAgent::GameStartGemScore;
        // Send as negative to distinguish from normal per-step gem deltas.
        // Python checks for negative gem_delta on empty obs to record game total.
        %msg = "[]|" @ -%totalGameGems @ "|0|1";
        AIBridge::sendState(%msg);
    }

    // Don't fully stop - just flag ready to restart. Restart whenever
    // auto-start is on, even if the trainer never connected this round, so an
    // unattended game keeps cycling rounds until a trainer shows up.
    if ($MLAgent::Enabled || $MLAgent::AutoStart) {
        echo("MLAgent: Round ended, auto-restarting in 2 seconds...");
        $MLAgent::Enabled = false;  // Temporarily disable updates

        // Auto-restart after brief delay
        schedule(2000, 0, "MLAgent::autoRestart");
    }
}

function MLAgent::autoRestart() {
    // Auto-restart the level for continuous training
    if ($Game::isMode["hunt"]) {
        echo("MLAgent: Restarting Hunt round...");

        // Close end game dialog if open
        if (isObject(MPEndGameDlg) && MPEndGameDlg.isAwake()) {
            Canvas.popDialog(MPEndGameDlg);
        }

        // Restart the mission
        commandToServer('restartLevel');

        // Re-enable ML agent. 1000 -> 100 ms on 2026-09-26 (pre-spin): the countdown begins with the restart
        // and the agent must be running for all of it. update() skips the post-restart dead zone by itself.
        schedule(100, 0, "MLAgent::start");
    }
}

// Hook into game start
function clientCmdGameStart() {
    Parent::clientCmdGameStart();
    MLAgent::onGameStart();
}

// Hook into setMessage to detect OOB (more reliable than callback system)
function clientCmdSetMessage(%message, %timeout) {
    if (%message $= "outOfBounds") {
        MLAgent::onOOB();
    }

    // Call original function
    PlayGui.setMessage(%message, %timeout);
}

// Hook into game end
function clientCmdGameEnd() {
    Parent::clientCmdGameEnd();
    MLAgent::onGameEnd();
}

// Test function to manually trigger OOB (for debugging)
function testOOB() {
    echo("=== MANUAL OOB TEST ===");
    echo("Calling MLAgent::onOOB() directly...");
    MLAgent::onOOB();
    echo("Test complete.");
}

// Enable diagnostic mode: observations are sent to Python but you control the marble.
// Run this in the game console BEFORE the Hunt round starts.
// Then start python diagnostic.py and play normally.
// Recording mode: YOU play, the observer streams every tick to
// ml_agent/record_demos.py together with your inputs, for behaviour cloning.
// Enabled automatically by the "RECORD" handshake above when record_demos.py
// is the server (or manually via MLAgent::enableRecording() in the console).
// Observations are recorded in the agent's fixed frame (yaw 0 = world) while
// your camera stays free; your key direction is rotated into that frame on the
// Python side.
function MLAgent::enableRecording() {
    $MLAgent::DiagnosticMode = true;
    $MLAgent::RecordMode = true;
    $MLAgent::AutoStart = true;
    $AIObserver::ForceYaw = 0;
    setTimeScale(1.0);
    // 2026-10-21 (operator: "i still can't move camera left to right"): an -autotrain game pins the render view at
    // yaw 0 from the first frame (viewYawWatch, 2026-09-26), so a human recording a demo turned the steering with
    // the mouse while the picture stayed put. Release the pin while recording; disableRecording restores it.
    $MLAgent::ViewYawOn = false;
    if (isObject($MP::MyMarble)) $MP::MyMarble.clearViewYaw();
    // 2026-10-21 (operator: "LOCK THE CAMERA FROM BEING MOVED BY ANYTHING BUT THE MOUSE"): the recorded yaw jumps
    // to exactly 0 a few times a round, i.e. something resets the marble camera. While recording, a 16 ms watchdog
    // keeps the marble camera at the script's mouse/arrow-integrated $cameraYaw: any other writer is undone on the
    // next tick (a new marble, i.e. a respawn, re-syncs instead, as in normal play).
    $MLRecordCam::Marble = "";
    $MLRecordCam::Restored = 0;
    if (!$MLRecordCam::Running) { $MLRecordCam::Running = true; schedule(16, 0, "MLRecordCam::watch"); }
    // 2026-12-30 (operator: the camera angle changes every ~30 s while recording; keys drop at the same moment): the
    // cause of those snaps. The recorder's "RECORD" replies are control words, one consumed per tick. On a tick with
    // none queued (the recorder is busy with its 30 s save, or two ticks ran before a reply came in) MLAgent::update
    // fell back to $AIBridge::LastAction, still its start value "0,0,0,0,0,0". The handshake read that as a trainer's
    // action: recording mode off, the zero action executed (all keys cleared, camera set to yaw 0 through
    // setMarbleCamYaw, which also moves $cameraYaw, so the watchdog above saw nothing), and the next "RECORD" switched
    // recording back on. Measured with a recorder that stalls 0.6 s every 5 s: 107 ticks out of recording mode in 22 s
    // before, 0 after. With no held action a tick without a reply does nothing; a real trainer's numeric reply still
    // sets LastAction and ends recording as before.
    $AIBridge::LastAction = "";
    echo("=== RECORDING MODE ENABLED ===");
    echo("You control the marble at normal speed. Every tick is streamed to record_demos.py.");
    echo("Start: python record_demos.py   then host the map and play.");
}

function MLRecordCam::watch() {
    if (!$MLAgent::RecordMode) { $MLRecordCam::Running = false; return; }
    if (isObject($MP::MyMarble)) {
        %id = $MP::MyMarble.getId();
        if (%id != $MLRecordCam::Marble) {
            // a fresh marble (respawn): the game would face the spawn pad's direction; the operator wants the view
            // to stay where the mouse left it (2026-10-21: every remaining snap in the demo was a respawn)
            $MLRecordCam::Marble = %id;
            if ($cameraYaw !$= "") $MP::MyMarble.setCameraYaw($cameraYaw);
            else $cameraYaw = $MP::MyMarble.getCameraYaw();
        } else {
            %d = $MP::MyMarble.getCameraYaw() - $cameraYaw;
            while (%d > $pi) %d -= 2 * $pi;
            while (%d < -$pi) %d += 2 * $pi;
            if (mAbs(%d) > 0.3) {
                $MP::MyMarble.setCameraYaw($cameraYaw);
                $MLRecordCam::Restored++;
                echo("MLRecordCam: camera yaw moved " @ mRadToDeg(%d) @ " deg by something other than the mouse; restored (" @ $MLRecordCam::Restored @ ")");
            }
        }
    }
    schedule(16, 0, "MLRecordCam::watch");
}

function MLAgent::disableRecording() {
    $MLAgent::DiagnosticMode = false;
    $MLAgent::RecordMode = false;
    $AIObserver::ForceYaw = 0;     // world frame stays pinned (see the top of this file)
    if ($MLAgent::Enabled)
        setTimeScale($MLAgent::TrainingSpeed);
    $MLAgent::ViewYawOn = true;    // the navigator's fixed view again (released for the human by enableRecording)
    $MLAgent::ViewYawApplied = "";
    echo("=== RECORDING MODE DISABLED ===");
}

function MLAgent::enableDiagnostic() {
    $MLAgent::DiagnosticMode = true;
    $MLAgent::AutoStart = true;
    setTimeScale(1.0);
    echo("=== DIAGNOSTIC MODE ENABLED ===");
    echo("Observations will be sent to Python server but YOU control the marble.");
    echo("Start: python diagnostic.py");
    echo("Then start a Hunt round normally.");
}

//------------------------------------------------------------------------------
// Unattended training: host and start a round automatically
//
// ml_agent/run_game_loop.ps1 launches the game with "-autotrain <MissionName>".
// (The engine's own -mission argument does nothing on the client in this build:
// the mod's argument handler is activated after the arguments were parsed.)
// This replays what a person does offline: Play, pick the map, Play (single
// player; hosting/joining lobbies for self-play is future work). Every step
// waits for the game state it needs rather than a fixed delay. Once the round is running,
// the existing auto-start (onTimerStart) and round-end auto-restart take over.
//------------------------------------------------------------------------------

$MLAgent::AutoTrainMission = "";
$MLAgent::EvalRandomStart = false;
// Console numeric formatting uses six significant digits. Preserve decimal
// seed strings through the engine's integer console argument, including rounds.
function MLAgent::huntRoundSeed(%seed, %round) {
    %result = ""; %carry = 0;
    %a = strLen(%seed) - 1; %b = strLen(%round) - 1;
    while (%a >= 0 || %b >= 0 || %carry) {
        %x = (%a >= 0) ? getSubStr(%seed, %a, 1) : 0;
        %y = (%b >= 0) ? getSubStr(%round, %b, 1) : 0;
        %a--; %b--;
        %sum = %x + %y + %carry;
        %result = (%sum % 10) @ %result;
        %carry = mFloor(%sum / 10);
    }
    return %result;
}
for ($MLAgent::_argi = 1; $MLAgent::_argi < $Game::argc; $MLAgent::_argi++) {
    if ($Game::argv[$MLAgent::_argi] $= "-aiseed" && $MLAgent::_argi + 1 < $Game::argc) {
        $MLAgent::EvalSeed = $Game::argv[$MLAgent::_argi + 1];
        $MLAgent::EvalRound = 0;
    }
    if ($Game::argv[$MLAgent::_argi] $= "-airandomstart") {
        $MLAgent::EvalRandomStart = true;
    }
    if ($Game::argv[$MLAgent::_argi] $= "-aicompetitive" && $MLAgent::_argi + 1 < $Game::argc) {
        $MLAgent::Competitive = $Game::argv[$MLAgent::_argi + 1] + 0;
    }
    if ($Game::argv[$MLAgent::_argi] $= "-autotrain" && $MLAgent::_argi + 1 < $Game::argc) {
        $MLAgent::AutoTrainMission = $Game::argv[$MLAgent::_argi + 1];
    }
    // -aiport N: TCP port of the Python server (default 8888). Lets several
    // game instances feed one trainer, each on its own port (2026-09-16).
    if ($Game::argv[$MLAgent::_argi] $= "-aiport" && $MLAgent::_argi + 1 < $Game::argc) {
        $AIBridge::Port = $Game::argv[$MLAgent::_argi + 1] + 0;
        echo("MLAgent: -aiport " @ $AIBridge::Port);
    }
    // -aispeed N: training time scale (default $MLAgent::TrainingSpeed).
    if ($Game::argv[$MLAgent::_argi] $= "-aispeed" && $MLAgent::_argi + 1 < $Game::argc) {
        $MLAgent::TrainingSpeed = $Game::argv[$MLAgent::_argi + 1] + 0;
        echo("MLAgent: -aispeed " @ $MLAgent::TrainingSpeed);
    }
}
if ($MLAgent::AutoTrainMission !$= "") {
    echo("MLAgent: -autotrain " @ $MLAgent::AutoTrainMission @ " -- will host and start the round automatically");
    schedule(5000, 0, "MLAgent::autoTrainStage", 1);
    // FIXED VIEW FROM THE FIRST FRAME (2026-09-26, operator): the render-only view yaw used to arrive with
    // Python's VIEWYAW after GO, so the picture swung once the round was already running. An -autotrain game
    // is always driven by the navigator, which sends VIEWYAW 0 unless NAV_VIEWYAW says otherwise, so start
    // with that view and apply it to every marble the moment it exists. A VIEWYAW from Python still
    // overrides it ("VIEWYAW off" restores the marble camera).
    $MLAgent::ViewYawOn = true;
    $MLAgent::ViewYaw = 0;
    $MLAgent::ViewYawApplied = "";
    schedule(0, 0, "MLAgent::viewYawWatch");    // scheduled: the function is defined below this block
}

function MLAgent::viewYawWatch() {
    if ($MLAgent::ViewYawOn && isObject($MP::MyMarble) && $MLAgent::ViewYawApplied !$= $MP::MyMarble.getId()) {
        $MP::MyMarble.setViewYaw($MLAgent::ViewYaw);
        $MLAgent::ViewYawApplied = $MP::MyMarble.getId();
    }
    schedule(16, 0, "MLAgent::viewYawWatch");
}

function MLAgent::autoTrainStage(%stage) {
    %mission = $MLAgent::AutoTrainMission;
    if (%mission $= "")
        return;
    // Stage 1: main menu loaded -> "Play" (single-player level select; no
    // login, no hosting). This is the offline path used for training and tests.
    if (%stage == 1) {
        if (!$Menu::Loaded) {
            schedule(1000, 0, "MLAgent::autoTrainStage", 1);
            return;
        }
        echo("MLAgent: autotrain: opening the level select");
        PlayMissionGui.open();
        schedule(1500, 0, "MLAgent::autoTrainStage", 2);
        return;
    }
    // Stage 2: level select is up -> select the mission (game mode and
    // difficulty are resolved from the file) and press Play
    if (%stage == 2) {
        if (RootGui.getContent().getName() !$= "PlayMissionGui") {
            schedule(1000, 0, "MLAgent::autoTrainStage", 2);
            return;
        }
        %file = findNamedFile(%mission, ".m?s");
        if (%file $= "") {
            error("MLAgent: autotrain: mission not found: " @ %mission);
            $MLAgent::AutoTrainMission = "";
            return;
        }
        %info = getMissionInfo(%file);
        if (!isObject(%info)) {
            error("MLAgent: autotrain: no mission info for " @ %file);
            $MLAgent::AutoTrainMission = "";
            return;
        }
        // PlayMissionGui::setSelectedMission compares the full file string
        // against the list entries, which use a different path form, so it
        // silently keeps the default selection (King of the Marble). Select
        // by file base name instead.
        // Hunt missions carry game = "Ultra" in their info block, but the
        // level select lists them under the "Hunt" game (with the difficulty
        // as the type), so pick the list by game mode.
        %game = (%info.gameMode $= "Hunt") ? "Hunt" : resolveMissionGame(%info);
        // The file's folder is only a guess at the difficulty (a custom hunt
        // mission under hunt/custom/nuked/ resolves to "Nuked" but the level
        // select files it under Hunt > Custom), so try that first and then
        // walk every difficulty list of the game until the file turns up.
        %guess = resolveMissionType(%info);
        %diffs = PlayMissionGui.getDifficultyList(%game);
        %found = -1;
        for (%d = -1; %d < getRecordCount(%diffs) && %found < 0; %d++) {
            %type = (%d < 0) ? %guess : getField(getRecord(%diffs, %d), 0);
            if (%d >= 0 && %type $= %guess)
                continue;
            if (!PlayMissionGui.ml.hasMissionList(%game, %type))
                continue;
            %list = PlayMissionGui.getMissionList(%game, %type);
            if (!isObject(%list)) {
                PlayMissionGui.buildMissionList(%game, %type);
                %list = PlayMissionGui.getMissionList(%game, %type);
            }
            if (!isObject(%list))
                continue;
            for (%i = 0; %i < %list.getSize(); %i++) {
                if (strlwr(fileBase(%list.getEntry(%i).file)) $= strlwr(fileBase(%file))) {
                    %found = %i;
                    break;
                }
            }
        }
        if (%found < 0) {
            error("MLAgent: autotrain: " @ %file @ " is not in any " @ %game @ " level list (guessed " @ %guess @ ")");
            $MLAgent::AutoTrainMission = "";
            return;
        }
        PlayMissionGui.setGame(%game);
        PlayMissionGui.setMissionType(%type);
        PlayMissionGui.showMissionList();
        PlayMissionGui.setMissionByIndex(%found);
        echo("MLAgent: autotrain: selected " @ %file @ " (list index " @ %found @ ")");
        // First Play preloads the mission behind the menu ($Menu::Loaded goes
        // false); the round only starts from a Play once it is loaded again,
        // so wait for that in stage 4.
        PlayMissionGui.play();
        schedule(500, 0, "MLAgent::autoTrainStage", 4);
        return;
    }
    // Stage 4: mission preloaded behind the menu -> Play starts the round
    if (%stage == 4) {
        if (!$Menu::Loaded || $Menu::Loading) {
            schedule(500, 0, "MLAgent::autoTrainStage", 4);
            return;
        }
        echo("MLAgent: autotrain: mission preloaded, playing");
        PlayMissionGui.play();
        schedule(20000, 0, "MLAgent::autoTrainStage", 3);
        return;
    }
    // Stage 3: if nothing is running after 20 s, try the menu again
    if (%stage == 3) {
        if (!$Game::Running) {
            echo("MLAgent: autotrain: round did not start, retrying");
            schedule(0, 0, "MLAgent::autoTrainStage", 1);
        }
    }
}
