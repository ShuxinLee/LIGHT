# H36C actual full long-arrival prediction experiment, frozen before fresh data

## Authorization and exclusions

Human ongoing individualbehavior-to-timing-to-efficiency authorization plus H36B
fresh36100engineering PASS permits this SEPARATE fullprediction experiment after
actual source/runtime tests PASS and SHA registration. No oldsmoke/collector/model/
retiredheldout/formal is rerun or fitted. H35 labelgain0/0% originalFAIL remains.
This is the ONE H36source-scale supplementary hypothesis, not a newwindow/model
search. H36A80s source geometry and all prospective prediction gates unchanged.
Frozen H36A/B and nativeagent/world/trainer sources stay byte-identical.

## Actual seeds, budget and phases

Freshcontinuous nativeFixedTime30 data, all16 originalfourphases/10s decisions/
3s yellow/0.5s ticks, sameOD/departures/route/vTypes/demand/nativeSchemeA reward.
Train36101/36102 each1800s, calibration36103/1800s: collect+independentlyaudit
allthree safely BEFORE fitting. ExactlyONEsix-model fit on ONLY NEWtrainingrows,
diagnosticcalibration ONLY new36103. Freezeprofile SHA/manifest before launching
heldout36201/36202 each1800s. No heldout data read or collection until freeze.
Total18000environmentticks, no branches/oracle/teacher/save-load,0RLupdates.
At most2independentprocessworkers,1CPUthread each; noGPUlearner. Include actual
collector/feature/knownplan/raw/audit/fit/evaluation CPU/walltime in receipts;
do not call equalepisodes equalcompute or strongest-control-baseline validation.

87predefined cohortstarts0,20,...,1720s perrun, eachcomplete80s. Initialcurrent
incomingcars distance>200m/withinactual lane length, firstTLS observedintent,
arrival<=20m; originallyintended actualcrossing fallback only for skipped20m
tick. No latervehicles join; noselection by futuregreenend/successfularrival.
Nonarrivals event0/restrictedtime80/censored, NOT trueETA80. Partialfailurecohorts
and unfinishedcars preserved, no fit/test of incomplete/unsafe datasets.

## Exact common features and matched predictors

Identical23physical inputs plus2source-known FTplan coords for allthree arms.
Known80sprogram frozen BEFORE subsequentticks from currentclock/nativeFTsource,
notfuturetraffic or observedfuturegreen. Leaderdistancecap200 unchanged despite
whole-road cohortscope. Extra current_phase metadata is coverageonly, not an
additional input or outcome. Both current and next vehiclelabel scopes are only
currentlyvisible; no gridproportions/routecontinuation/futuredepartures as inputs.
Optional3styleonehots; missinglabel precisephysicalprediction fallback after
prediction. SyntheticvType is privilegedcontrolled input, not realdriverlabels.
Currentnode/window labelpermutation36104 preservesmultiset/missingpositions.
FirstTLS intent is not a futureactualturn label; realizedchanges retained.

Six HistGradientBoostingRegressor models: physical/BH/permutation x indicator/
restricted-arrival-time. Everymodel: squared_error,80iterations,learning_rate.05,
max_leaf_nodes8,max_depth3,min_samples_leaf100,l2_regularization1,max_bins64,
early_stoppingfalse,random_state36199. No hyperparameter tuning/window scan.
Fit once, never overwrite. SAME selectedrows and capacitysettings for allarms.
Originalboundedtraincap100000, globally sort newtrain CURRENTrow identities by
SHA256(seed:decision:vehicle), takefirst100000 (orall iffewer). Selection is
outcome/style independent. Bothlabels/modelarms shareselection. Save selectedkey
SHA and selectedfeature/label receipts. Support gates use ACTUAL SELECTED fitting
rows, not globalfullrowcounts as proof of each node/phase/style coverage.
Everyevaluatedcurrentnode/phase must have >=100selected rows and>=5arrivals;
eachstyle>=200selected rows. Unknown unsupported/missing inputs cannotPASS.
Report bothfull andselectedcoverage; keep allfullrow outcomes/exclusions.
Probability clipped[0,1], restrictedtime[0,80]. Missingbehavior/permutationlabel
predictions EXACT physicalmodel prediction, not just zero featureblock assumed
equivalent afterdifferenttraining. No model/feature expansion from H36A proposal.

Calibration90%absolute-error quantile(methodhigher) is diagnostic, not a physical
safety/coverage guarantee and not used to tune coefficients orheldout decisions.

## Gate and arithmetic

Twoheldouts, matchedseed sameCURRENTrows. Mainarrival restrictedtimeMAE overALL
initialrows includingcensored. Improvement=(physicalMAE-BHMAE)/physicalMAE*100.
Bothseed gains positive AND arithmeticmean of TWOpaired percentages>=5%.
BHbeats same-capacitypermutation restrictedMAE on BOTHseeds. ArrivalBrier <=
physical eachseed. Falsearrival cost =100*(mean(pBH>=.5 AND event0)-mean(pPhysical
>=.5 AND event0)), denominator ALLeligibleinitialrows, at most2percentagepoints
eachseed. This is originalprospectivefalsearrivalrate meaning, not a posthoc
conditionalprecision normalization. Missing/nonpositive baseline cannotPASS.
Record single-cohort currentmovement predictedcountMAE only as diagnostic,
normalizing87windows x192movements and retainingemptycurrentcohorts; notmaingate.
No sample deletion, seed replacement, ratioofgrandmeans, significantclaim or
unseen-driver/networkgeneralization. n=2seeds and repeated/overlappingcars stated.

Necessary fullqualification: complete3600ticks/180native20tickmeans/87cohorts,
all16/source192movementmapping/currentphysical/knownplans/permutation/labels/
originalnativeSchemeA reward/queue/signeddelay andfrozen hashes reconstruct;
zero recordedcollision/teleport/illegal/shortyellow/route/type/phase errors.
Native warnings retained. RawPPO agents rewardonly, weights/buffer/optimizers
unchanged; no steering/route/vehicle speed controls or futuretrafficoracle.
Queue=mean16incoming stoppedSUM(speed<.1), delay originalsignedunitlesslane-road-
node speedloss, notseconds/vehicle; negative values/unfinished/censoring retained.
No reward ranking, Word/PDF, Graph/Confidence or additionalneural architecture.

## Execution, failures, independent review and next gate

Actualregistration freezes script/helper/tests/auditor/outcomereviewer/settings/
protocol/config/net/route/library/runtimeinputs SHA and all protectedprior
receipts before sourcegate/newtraffic. SeparateWSLlocal status/log/output perseed,
nonblockingcontrollerlock/atomicclaim/uniqueexclusiveoutput; alreadyclaimed,
completedorfailed seeds cannotrerun. Resume requires separate stale-evidence
investigation, not automaticretry. Copysynchronizedoutputs withSHA. Activeany
controller/child/audit/fit/evaluator/reviewer => onlylightmonitor, no concurrent
largeaudit/launch/frozenedits. Max2worker uses actualWSLquota nothost40GB.

Serial fullstagecontroller: newtrain/calib qualification -> oncefit/profileSHA
-> freshheldouts qualification -> gates -> registeredindependentoutcomereview.
Independently reconstruct rawclock/features/plan/labels/signedmetrics/rewards/
nativephase/route/type and postfit actualtreeforward/selection/coverage/calibration/
allpaired arithmetic, model/outputhashes and profile-before-heldoutchronology.
An engineeringFAIL keeps allresidues; only boundedversionedlocal repair basedon
evidence, no fullbatchretry or thresholdchange. MethodcollectorFAIL stops full
gate, do not finishunsafe candidate just for appearances. FAILpredictioncloses
ONEH36supplement and writes fullnegative report; no newarchitecture blindsearch.

PredictionPASS permits ONLY separatelyregistered supported-action/control
validation, notonlineoracle use/RLtraining/200ep/formal. Finalqueueandnativeapprox
delay>=10% belongsindependentformal againststrongestSAFEfairTOTALbudget baselines,
withmatchedphysical/BH/permutationincrement andTT/throughput/safety/crossseed
audit. No forcingnumericresult orclaiminggloballyoptimal/acceptedpaper.
