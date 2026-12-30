/*
 *    RCARF.java
 *
 *    @author Andres L. Suarez-Cetrulo (andres dot suarez-cetrulo at ucd dot ie)
 *
 *    Licensed under the Apache License, Version 2.0 (the "License");
 *    you may not use this file except in compliance with the License.
 *    You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 *    Unless required by applicable law or agreed to in writing, software
 *    distributed under the License is distributed on an "AS IS" BASIS,
 *    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *    See the License for the specific language governing permissions and
 *    limitations under the License.
 */
package moa.classifiers.meta;

import com.github.javacliparser.FlagOption;
import com.github.javacliparser.FloatOption;
import com.github.javacliparser.IntOption;
import com.github.javacliparser.MultiChoiceOption;
import com.github.javacliparser.StringOption;
import com.yahoo.labs.samoa.instances.Instance;
import java.io.IOException;
import java.io.PrintWriter;
import java.io.Serializable;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.HashMap;
import java.util.Map;
import java.util.Map.Entry;
import java.util.Set;
import java.util.concurrent.Callable;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import moa.capabilities.CapabilitiesHandler;
import moa.capabilities.Capability;
import moa.capabilities.ImmutableCapabilities;
import moa.classifiers.AbstractClassifier;
import moa.classifiers.Classifier;
import moa.classifiers.MultiClassClassifier;
import moa.classifiers.core.driftdetection.ChangeDetector;
import moa.classifiers.trees.ARFHoeffdingTree;
import moa.core.DoubleVector;
import moa.core.InstanceExample;
import moa.core.Measurement;
import moa.core.MiscUtils;
import moa.evaluation.BasicClassificationPerformanceEvaluator;
import moa.evaluation.RCARFWindowClassificationPerformanceEvaluator;
import moa.evaluation.LearningPerformanceEvaluator;
import moa.options.ClassOption;

/**
 * Recurring Concepts Adaptive Random Forest (RCARF).
 *
 * <p>Extends Adaptive Random Forest (Gomes et al., Machine Learning, 2017) with
 * a shared per-ensemble Concept History of pre-warning base learners evaluated
 * over dynamically resized comparison windows during drift warnings, optional
 * false-alarm filtering, and LUFO capacity bounding.</p>
 *
 * @author Andres L. Suarez-Cetrulo (andres dot suarez-cetrulo at ucd dot ie)
 * @version $Revision: 1 $
 */
public class RCARF extends AbstractClassifier implements MultiClassClassifier, CapabilitiesHandler {

    private static final long serialVersionUID = 1L;

    @Override
    public String getPurposeString() {
        return "Recurring Concepts Adaptive Random Forest algorithm for evolving data streams from Suarez-Cetrulo et al.";
    }

    public ClassOption baseLearnerOption = new ClassOption(
            "baseLearner",
            'l',
            "Classifier to train.",
            Classifier.class,
            "trees.ARFHoeffdingTree -e 2000000 -g 50 -c 0.01");

    public IntOption ensembleSizeOption = new IntOption(
            "ensembleSize", 's', "The number of trees.", 10, 1, Integer.MAX_VALUE);

    public MultiChoiceOption mFeaturesModeOption = new MultiChoiceOption(
            "mFeaturesMode",
            'o',
            "Defines how m, defined by mFeaturesPerTreeSize, is interpreted. M represents the total number of features (only for ARFHoeffdingTree).",
            new String[] {
                "Specified m (integer value)",
                "sqrt(M)+1",
                "M-(sqrt(M)+1)",
                "Percentage (M * (m / 100))"
            },
            new String[] {"SpecifiedM", "SqrtM1", "MSqrtM1", "Percentage"},
            1);

    public IntOption mFeaturesPerTreeSizeOption = new IntOption(
            "mFeaturesPerTreeSize",
            'm',
            "Number of features allowed for each split. Negative values correspond to M - m (only for ARFHoeffdingTree).",
            2,
            Integer.MIN_VALUE,
            Integer.MAX_VALUE);

    public FloatOption lambdaOption = new FloatOption(
            "lambda", 'a', "The lambda parameter for Poisson bagging.", 6.0, 1.0, Float.MAX_VALUE);

    public IntOption numberOfJobsOption = new IntOption(
            "numberOfJobs",
            'j',
            "Total number of concurrent jobs (-1 = available processors, 0 or 1 = single-threaded for bit-exact reproducibility).",
            1,
            -1,
            Integer.MAX_VALUE);

    public ClassOption driftDetectionMethodOption = new ClassOption(
            "driftDetectionMethod",
            'x',
            "Change detector for drifts and its parameters.",
            ChangeDetector.class,
            "ADWINChangeDetector -a 1.0E-5");

    public ClassOption warningDetectionMethodOption = new ClassOption(
            "warningDetectionMethod",
            'p',
            "Change detector for warnings (starts training background learner).",
            ChangeDetector.class,
            "ADWINChangeDetector -a 1.0E-4");

    public FlagOption disableWeightedVote = new FlagOption(
            "disableWeightedVote", 'w', "Disable accuracy-weighted ensemble voting.");

    public FlagOption disableDriftDetectionOption = new FlagOption(
            "disableDriftDetection", 'u', "Disable drift detection and background learners.");

    public FlagOption disableBackgroundLearnerOption = new FlagOption(
            "disableBackgroundLearner", 'q', "Disable background learners (reset tree immediately on drift).");

    /**
     * Disables Concept History storage and retrieval. Shadows {@code AbstractClassifier.randomSeedOption}
     * ({@code -r}) on the MOA CLI; set the classifier seed programmatically via {@code setRandomSeed(int)}.
     */
    public FlagOption disableRecurringDriftDetectionOption = new FlagOption(
            "disableRecurringDriftDetection",
            'r',
            "Disable Concept History storage and retrieval (reverts to standard ARF drift handling).");

    public FlagOption rememberConceptWindowOption = new FlagOption(
            "rememberConceptWindow",
            'i',
            "Remember the last window size when retrieving a historical concept.");

    public IntOption defaultWindowOption = new IntOption(
            "defaultWindow", 'd', "Default number of instances in dynamic sliding windows.", 10, 1, Integer.MAX_VALUE);

    public IntOption windowIncrementsOption = new IntOption(
            "windowIncrements",
            'c',
            "Increment or decrement step size in dynamic sliding windows.",
            1,
            1,
            Integer.MAX_VALUE);

    public IntOption minWindowSizeOption = new IntOption(
            "minWindowSize", 'z', "Minimum window size in dynamic sliding windows.", 5, 1, Integer.MAX_VALUE);

    public IntOption windowResizePolicyOption = new IntOption(
            "windowResizePolicy",
            'y',
            "Policy to update comparison window sizes (0: error vs prior error, 1: error margin vs threshold, 2: subwindow accuracy).",
            0,
            0,
            2);

    public FloatOption thresholdOption = new FloatOption(
            "thresholdOption",
            't',
            "Decision threshold for dynamic window policy 1 (-1 disables threshold).",
            0.65,
            -1,
            Float.MAX_VALUE);

    public FlagOption resizeAllWindowsOption = new FlagOption(
            "resizeAllWindows", 'b', "Enable dynamic window resizing on stored Concept History learners.");

    public StringOption eventsLogFileOption = new StringOption(
            "eventsLogFile",
            'e',
            "Destination file path for drift and warning event logs (empty disables logging).",
            "");

    public FlagOption disableEventsLogFileOption = new FlagOption(
            "disableEventsLogFile", 'g', "Disable exporting drift and warning event logs.");

    public IntOption logLevelOption = new IntOption(
            "eventsLogFileLevel",
            'h',
            "Event log verbosity (0: drifts only, 1: drifts and warnings, 2: every training instance).",
            1,
            0,
            2);

    public ClassOption evaluatorOption = new ClassOption(
            "baseClassifierEvaluator",
            'f',
            "Classification performance evaluation method in each base classifier for voting.",
            LearningPerformanceEvaluator.class,
            "BasicClassificationPerformanceEvaluator");

    public IntOption driftDecisionMechanismOption = new IntOption(
            "driftDecisionMechanism",
            'k',
            "Drift decision policy (0: always switch, 1: false alarm if background learner is missing, 2: also false alarm if active learner has lowest error).",
            0,
            0,
            2);

    public IntOption maxConceptHistorySizeOption = new IntOption(
            "maxConceptHistorySize",
            'n',
            "Maximum concepts stored in Concept History under LUFO eviction (0 = unlimited; set > 0 on long streams to bound warning cost).",
            0,
            0,
            Integer.MAX_VALUE);

    protected static final int FEATURES_M = 0;
    protected static final int FEATURES_SQRT = 1;
    protected static final int FEATURES_SQRT_INV = 2;
    protected static final int FEATURES_PERCENT = 3;

    protected static final int SINGLE_THREAD = 0;

    protected RCARFBaseLearner[] ensemble;
    protected long instancesSeen;
    protected int subspaceSize;
    protected BasicClassificationPerformanceEvaluator evaluator;
    protected ConceptHistory conceptHistory;

    private transient ExecutorService executor;
    private transient int activeExecutorJobs;
    transient PrintWriter eventsLogFile;

    @Override
    public void resetLearningImpl() {
        closeResources();
        this.ensemble = null;
        this.subspaceSize = 0;
        this.instancesSeen = 0;
        this.evaluator = new BasicClassificationPerformanceEvaluator();
        this.conceptHistory = null;
        initExecutorIfNeeded();
    }

    public void closeResources() {
        if (this.executor != null) {
            this.executor.shutdownNow();
            this.executor = null;
        }
        this.activeExecutorJobs = 0;
        if (this.eventsLogFile != null) {
            this.eventsLogFile.flush();
            this.eventsLogFile.close();
            this.eventsLogFile = null;
        }
    }

    private void initExecutorIfNeeded() {
        int numberOfJobs = (this.numberOfJobsOption.getValue() == -1)
                ? Runtime.getRuntime().availableProcessors()
                : this.numberOfJobsOption.getValue();
        if (numberOfJobs <= 1) {
            if (this.executor != null) {
                this.executor.shutdownNow();
                this.executor = null;
                this.activeExecutorJobs = 0;
            }
            return;
        }
        if (this.executor == null || this.activeExecutorJobs != numberOfJobs) {
            if (this.executor != null) {
                this.executor.shutdownNow();
            }
            ThreadPoolExecutor pool = new ThreadPoolExecutor(
                    numberOfJobs,
                    numberOfJobs,
                    5L,
                    TimeUnit.SECONDS,
                    new LinkedBlockingQueue<Runnable>(),
                    r -> {
                        Thread t = Executors.defaultThreadFactory().newThread(r);
                        t.setDaemon(true);
                        return t;
                    });
            pool.allowCoreThreadTimeOut(true);
            this.executor = pool;
            this.activeExecutorJobs = numberOfJobs;
        }
    }

    private synchronized ChangeDetector copyPreparedDetector(ClassOption option) {
        return ((ChangeDetector) getPreparedClassOption(option)).copy();
    }

    @Override
    public void trainOnInstanceImpl(Instance instance) {
        ++this.instancesSeen;
        if (this.ensemble == null) {
            initEnsemble(instance);
        }
        initExecutorIfNeeded();

        // 1. Evaluate historical Concept History models only while at least one tree has an open warning window.
        if (!this.disableRecurringDriftDetectionOption.isSet()
                && this.conceptHistory != null
                && this.conceptHistory.historyList != null
                && this.conceptHistory.modelsOnWarning.containsValue(true)
                && !this.conceptHistory.historyList.isEmpty()) {
            for (Concept oldModel : this.conceptHistory.historyList.values()) {
                DoubleVector oldModelVote = new DoubleVector(oldModel.ConceptLearner.getVotesForInstance(instance));
                if (oldModel.ConceptLearner.internalWindowEvaluator != null
                        && oldModel.ConceptLearner.internalWindowEvaluator.getAmountOfApplicableModels() > 0) {
                    oldModel.ConceptLearner.internalWindowEvaluator.addResult(
                            new InstanceExample(instance), oldModelVote.getArrayRef());
                }
            }
        }

        Collection<TrainingRunnable> trainers = new ArrayList<TrainingRunnable>();
        for (int i = 0; i < this.ensemble.length; i++) {
            DoubleVector vote = new DoubleVector(this.ensemble[i].getVotesForInstance(instance));
            InstanceExample example = new InstanceExample(instance);

            // 2. Evaluate the active learner on the incoming instance.
            this.ensemble[i].evaluator.addResult(example, vote.getArrayRef());

            // 3. While a warning window is open on slot i, evaluate its background learner for drift comparison.
            if (!this.disableRecurringDriftDetectionOption.isSet()
                    && this.ensemble[i].bkgLearner != null
                    && this.ensemble[i].bkgLearner.internalWindowEvaluator != null
                    && this.ensemble[i].bkgLearner.internalWindowEvaluator.containsIndex(
                            this.ensemble[i].bkgLearner.indexOriginal)) {
                DoubleVector bkgVote = new DoubleVector(this.ensemble[i].bkgLearner.getVotesForInstance(instance));
                this.ensemble[i].bkgLearner.internalWindowEvaluator.addResult(example, bkgVote.getArrayRef());
            }

            // Online Poisson resampling weight (Oza and Russell, 2001; lambda=6 matches Leveraging Bagging).
            int k = MiscUtils.poisson(this.lambdaOption.getValue(), this.classifierRandom);
            if (k > 0) {
                if (this.executor != null) {
                    trainers.add(new TrainingRunnable(this.ensemble[i], instance, k, this.instancesSeen));
                } else {
                    this.ensemble[i].trainOnInstance(instance, k, this.instancesSeen);
                }
            }
        }

        if (this.executor != null && !trainers.isEmpty()) {
            try {
                this.executor.invokeAll(trainers);
            } catch (InterruptedException ex) {
                Thread.currentThread().interrupt();
                throw new RuntimeException("Interrupted while training RCARF ensemble threads.", ex);
            }
        }
    }

    @Override
    public double[] getVotesForInstance(Instance instance) {
        Instance testInstance = instance.copy();
        if (this.ensemble == null) {
            initEnsemble(testInstance);
        }
        DoubleVector combinedVote = new DoubleVector();

        for (int i = 0; i < this.ensemble.length; ++i) {
            DoubleVector vote = new DoubleVector(this.ensemble[i].getVotesForInstance(testInstance));
            if (vote.sumOfValues() > 0.0) {
                vote.normalize();
                double acc = this.ensemble[i].evaluator.getPerformanceMeasurements()[1].getValue();
                if (!this.disableWeightedVote.isSet() && acc > 0.0) {
                    for (int v = 0; v < vote.numValues(); ++v) {
                        vote.setValue(v, vote.getValue(v) * acc);
                    }
                }
                combinedVote.addValues(vote);
            }
        }
        return combinedVote.getArrayRef();
    }

    @Override
    public boolean isRandomizable() {
        return true;
    }

    @Override
    public void getModelDescription(StringBuilder out, int indent) {
        int treeCount = this.ensemble != null ? this.ensemble.length : this.ensembleSizeOption.getValue();
        int historyCount = (this.conceptHistory != null && this.conceptHistory.historyList != null)
                ? this.conceptHistory.historyList.size()
                : 0;
        out.append("RCARF (trees=")
                .append(treeCount)
                .append(", conceptHistory=")
                .append(historyCount)
                .append(')');
    }

    @Override
    protected Measurement[] getModelMeasurementsImpl() {
        int warnings = 0;
        int drifts = 0;
        if (this.ensemble != null) {
            for (RCARFBaseLearner member : this.ensemble) {
                if (member != null) {
                    warnings += member.numberOfWarningsDetected;
                    drifts += member.numberOfDriftsDetected;
                }
            }
        }
        int historyCount = (this.conceptHistory != null && this.conceptHistory.historyList != null)
                ? this.conceptHistory.historyList.size()
                : 0;
        return new Measurement[] {
            new Measurement("ensemble size", this.ensemble != null ? this.ensemble.length : 0),
            new Measurement("concept history size", historyCount),
            new Measurement("warnings detected", warnings),
            new Measurement("drifts detected", drifts)
        };
    }

    @Override
    public ImmutableCapabilities defineImmutableCapabilities() {
        if (this.getClass() == RCARF.class) {
            return new ImmutableCapabilities(Capability.VIEW_STANDARD, Capability.VIEW_LITE);
        }
        return new ImmutableCapabilities(Capability.VIEW_STANDARD);
    }

    protected void initEnsemble(Instance instance) {
        int ensembleSize = this.ensembleSizeOption.getValue();
        this.ensemble = new RCARFBaseLearner[ensembleSize];

        BasicClassificationPerformanceEvaluator classificationEvaluator =
                (BasicClassificationPerformanceEvaluator) getPreparedClassOption(this.evaluatorOption);

        this.subspaceSize = this.mFeaturesPerTreeSizeOption.getValue();

        // Only instantiate Concept History when explicit recurring-concept handling is enabled.
        if (!this.disableRecurringDriftDetectionOption.isSet()) {
            this.conceptHistory = new ConceptHistory(this.maxConceptHistorySizeOption.getValue());
        }

        String logPath = this.eventsLogFileOption.getValue();
        if (!this.disableEventsLogFileOption.isSet() && logPath != null && !logPath.trim().isEmpty()) {
            try {
                this.eventsLogFile = new PrintWriter(
                        Files.newBufferedWriter(Paths.get(logPath.trim()), StandardCharsets.UTF_8), true);
                logEvent(getEventHeaders());
            } catch (IOException e) {
                System.err.println("Warning: could not open eventsLogFile '" + logPath + "': " + e.getMessage());
                this.eventsLogFile = null;
            }
        } else {
            this.eventsLogFile = null;
        }

        // Compute feature subspace size m from mFeaturesModeOption and mFeaturesPerTreeSizeOption (negative % means 100% - |m|).
        int n = instance.numAttributes() - 1;
        switch (this.mFeaturesModeOption.getChosenIndex()) {
            case RCARF.FEATURES_SQRT:
                this.subspaceSize = (int) Math.round(Math.sqrt(n)) + 1;
                break;
            case RCARF.FEATURES_SQRT_INV:
                this.subspaceSize = n - (int) Math.round(Math.sqrt(n) + 1);
                break;
            case RCARF.FEATURES_PERCENT:
                double percent = this.subspaceSize < 0
                        ? (100 + this.subspaceSize) / 100.0
                        : this.subspaceSize / 100.0;
                this.subspaceSize = (int) Math.round(n * percent);
                break;
            default:
                break;
        }

        // Resolve negative relative subspace sizes (n - |m|) and clamp m to [1, n].
        if (this.subspaceSize < 0) {
            this.subspaceSize = n + this.subspaceSize;
        }
        if (this.subspaceSize <= 0) {
            this.subspaceSize = 1;
        }
        if (this.subspaceSize > n) {
            this.subspaceSize = n;
        }

        Classifier learner = (Classifier) getPreparedClassOption(this.baseLearnerOption);
        learner.resetLearning();

        for (int i = 0; i < ensembleSize; ++i) {
            if (learner instanceof ARFHoeffdingTree) {
                ((ARFHoeffdingTree) learner).subspaceSizeOption.setValue(this.subspaceSize);
            }
            this.ensemble[i] = new RCARFBaseLearner(
                    i,
                    learner.copy(),
                    (BasicClassificationPerformanceEvaluator) classificationEvaluator.copy(),
                    this.instancesSeen,
                    !this.disableBackgroundLearnerOption.isSet(),
                    !this.disableDriftDetectionOption.isSet(),
                    this.driftDecisionMechanismOption.getValue(),
                    this.driftDetectionMethodOption,
                    this.warningDetectionMethodOption,
                    false,
                    !this.disableRecurringDriftDetectionOption.isSet(),
                    false,
                    new Window(
                            this.defaultWindowOption.getValue(),
                            this.windowIncrementsOption.getValue(),
                            this.minWindowSizeOption.getValue(),
                            this.thresholdOption.getValue(),
                            this.rememberConceptWindowOption.isSet(),
                            this.resizeAllWindowsOption.isSet(),
                            this.windowResizePolicyOption.getValue()),
                    null,
                    this.logLevelOption.getValue());
        }
    }

    /**
     * Single ensemble member tracking active, background, and Concept History state.
     */
    protected final class RCARFBaseLearner implements Serializable {

        private static final long serialVersionUID = 1L;

        public int indexOriginal;
        public long createdOn;
        public long lastDriftOn;
        public long lastWarningOn;
        public Classifier classifier;
        public boolean isBackgroundLearner;
        public boolean isOldLearner;
        protected int timesUsed = 0;

        protected ClassOption driftOption;
        protected ClassOption warningOption;

        protected ChangeDetector driftDetectionMethod;
        protected ChangeDetector warningDetectionMethod;

        public boolean useBkgLearner;
        public boolean useDriftDetector;
        public boolean useRecurringLearner;
        public int driftDecisionMechanism;

        protected RCARFBaseLearner bkgLearner;
        protected Concept tmpCopyOfModel;
        public BasicClassificationPerformanceEvaluator evaluator;
        protected int numberOfDriftsDetected;
        protected int numberOfWarningsDetected;

        public RCARFWindowClassificationPerformanceEvaluator internalWindowEvaluator;
        protected double lastError;
        protected Window windowProperties;
        public int logLevel;

        public RCARFBaseLearner(
                int indexOriginal,
                Classifier classifier,
                BasicClassificationPerformanceEvaluator evaluatorInstantiated,
                long instancesSeen,
                boolean useBkgLearner,
                boolean useDriftDetector,
                int driftDecisionMechanism,
                ClassOption driftOption,
                ClassOption warningOption,
                boolean isBackgroundLearner,
                boolean useRecurringLearner,
                boolean isOldLearner,
                Window windowProperties,
                RCARFWindowClassificationPerformanceEvaluator bkgInternalEvaluator,
                int logLevel) {
            this.indexOriginal = indexOriginal;
            this.createdOn = instancesSeen;
            this.lastDriftOn = 0;
            this.lastWarningOn = 0;
            this.logLevel = logLevel;

            this.classifier = classifier;
            this.evaluator = evaluatorInstantiated;
            this.useBkgLearner = useBkgLearner;
            this.useRecurringLearner = useRecurringLearner;
            this.useDriftDetector = useDriftDetector;
            this.driftDecisionMechanism = driftDecisionMechanism;

            this.numberOfDriftsDetected = 0;
            this.numberOfWarningsDetected = 0;
            this.isBackgroundLearner = isBackgroundLearner;

            if (this.useDriftDetector) {
                this.driftOption = driftOption;
                this.driftDetectionMethod = copyPreparedDetector(this.driftOption);
            }

            if (this.useBkgLearner) {
                this.warningOption = warningOption;
                this.warningDetectionMethod = copyPreparedDetector(this.warningOption);
            }

            if (this.useRecurringLearner) {
                this.windowProperties = windowProperties;
                this.isOldLearner = isOldLearner;
                this.internalWindowEvaluator = bkgInternalEvaluator;
            }
        }

        public void reset() {
            // Transition to the winning background or retrieved Concept History learner when available.
            if (this.useBkgLearner && this.bkgLearner != null) {
                if (this.useRecurringLearner && conceptHistory != null) {
                    synchronized (conceptHistory) {
                        // Close this slot's warning window in CH evaluators and archive the pre-warning snapshot.
                        conceptHistory.modelsOnWarning.put(this.indexOriginal, false);
                        if (conceptHistory.historyList != null && !conceptHistory.historyList.isEmpty()) {
                            for (Concept oldModel : conceptHistory.historyList.values()) {
                                if (oldModel.ConceptLearner.internalWindowEvaluator != null
                                        && oldModel.ConceptLearner.internalWindowEvaluator.containsIndex(
                                                this.indexOriginal)) {
                                    oldModel.ConceptLearner.internalWindowEvaluator.deleteModel(this.indexOriginal);
                                }
                            }
                        }
                        if (this.tmpCopyOfModel != null) {
                            this.tmpCopyOfModel.addHistoryID(conceptHistory.nextID());
                            conceptHistory.addConcept(this.tmpCopyOfModel);
                            this.tmpCopyOfModel = null;
                        }
                    }

                    // Inherit the dynamically resized window when -i (rememberConceptWindow) is active.
                    int inheritedSize = this.bkgLearner.windowProperties.windowDefaultSize;
                    if (this.bkgLearner.windowProperties.rememberWindowSize
                            && this.bkgLearner.internalWindowEvaluator != null) {
                        if (this.bkgLearner.internalWindowEvaluator.containsIndex(this.indexOriginal)) {
                            inheritedSize = this.bkgLearner.internalWindowEvaluator.getWindowSize(this.indexOriginal);
                        } else if (this.bkgLearner.internalWindowEvaluator.containsIndex(
                                this.bkgLearner.indexOriginal)) {
                            inheritedSize = this.bkgLearner.internalWindowEvaluator.getWindowSize(
                                    this.bkgLearner.indexOriginal);
                        }
                    }
                    this.bkgLearner.windowProperties.setSize(inheritedSize);
                    this.windowProperties = this.bkgLearner.windowProperties;
                    this.internalWindowEvaluator = null;
                }
                this.classifier = this.bkgLearner.classifier;
                this.driftDetectionMethod = this.bkgLearner.driftDetectionMethod;
                this.warningDetectionMethod = this.bkgLearner.warningDetectionMethod;
                this.evaluator = this.bkgLearner.evaluator;
                this.createdOn = this.bkgLearner.createdOn;
                this.timesUsed = this.bkgLearner.timesUsed;
                this.bkgLearner = null;
            } else {
                this.classifier.resetLearning();
                this.createdOn = instancesSeen;
                this.timesUsed = 0;
                this.driftDetectionMethod = copyPreparedDetector(this.driftOption);
            }
            this.evaluator.reset();
        }

        public void trainOnInstance(Instance instance, double weight, long instancesSeen) {
            Instance weightedInstance = instance.copy();
            weightedInstance.setWeight(instance.weight() * weight);
            this.classifier.trainOnInstance(weightedInstance);
            if (this.bkgLearner != null) {
                this.bkgLearner.classifier.trainOnInstance(instance);
            }

            boolean falseAlarm = false;
            if (this.useDriftDetector && !this.isBackgroundLearner) {
                boolean correctlyClassifies = this.classifier.correctlyClassifies(instance);
                // Check warning detector to snapshot the pre-warning model and open a background comparison window.
                if (this.useBkgLearner) {
                    this.warningDetectionMethod.input(correctlyClassifies ? 0 : 1);
                    if (this.warningDetectionMethod.getChange()) {
                        this.lastWarningOn = instancesSeen;
                        this.numberOfWarningsDetected++;
                        if (this.useRecurringLearner) {
                            saveCurrentConcept();
                        }
                        startWarningWindow();
                    }
                }

                // Check drift detector to compare background and Concept History candidates before replacing the active model.
                this.driftDetectionMethod.input(correctlyClassifies ? 0 : 1);
                if (this.driftDetectionMethod.getChange()) {
                    this.lastDriftOn = instancesSeen;
                    this.numberOfDriftsDetected++;
                    if (this.useRecurringLearner) {
                        falseAlarm = selectNextActiveModel();
                    } else if (eventsLogFile != null && this.logLevel >= 1) {
                        logEvent(getBkgDriftEvent());
                    }

                    // A false alarm cancels the drift replacement while keeping any active warning open.
                    if (!falseAlarm) {
                        this.reset();
                    }
                }
            }
            if (eventsLogFile != null && this.logLevel >= 2) {
                logEvent(getTrainExampleEvent());
            }
        }

        public void saveCurrentConcept() {
            // Snapshot the active learner at warning onset so an uncorrupted pre-drift copy can enter Concept History on drift.
            this.lastError = this.evaluator.getFractionIncorrectlyClassified();
            RCARFBaseLearner snapshot = new RCARFBaseLearner(
                    this.indexOriginal,
                    this.classifier.copy(),
                    (BasicClassificationPerformanceEvaluator) this.evaluator.copy(),
                    this.createdOn,
                    this.useBkgLearner,
                    this.useDriftDetector,
                    this.driftDecisionMechanism,
                    this.driftOption,
                    this.warningOption,
                    true,
                    this.useRecurringLearner,
                    true,
                    this.windowProperties.copy(),
                    null,
                    this.logLevel);
            snapshot.timesUsed = this.timesUsed;

            this.tmpCopyOfModel = new Concept(
                    snapshot,
                    this.createdOn,
                    this.evaluator.getPerformanceMeasurements()[0].getValue(),
                    this.lastWarningOn);
            this.tmpCopyOfModel.timesUsed = this.timesUsed;
            this.tmpCopyOfModel.setErrorBeforeWarning(this.lastError);
        }

        public void startWarningWindow() {
            // Attach this slot's warning window to all Concept History models and spawn a fresh background learner.
            this.bkgLearner = null;
            if (this.useRecurringLearner && conceptHistory != null) {
                this.internalWindowEvaluator = null;
                synchronized (conceptHistory) {
                    conceptHistory.modelsOnWarning.put(this.indexOriginal, true);
                    if (conceptHistory.historyList != null && !conceptHistory.historyList.isEmpty()) {
                        for (Concept oldModel : conceptHistory.historyList.values()) {
                            if (oldModel.ConceptLearner.internalWindowEvaluator != null) {
                                oldModel.ConceptLearner.internalWindowEvaluator.addModel(
                                        this.indexOriginal, this.lastError, this.windowProperties.windowSize);
                            } else {
                                RCARFWindowClassificationPerformanceEvaluator tmpInternalWindow =
                                        new RCARFWindowClassificationPerformanceEvaluator(
                                                this.windowProperties.getSize(),
                                                this.windowProperties.getIncrements(),
                                                this.windowProperties.getMinSize(),
                                                this.lastError,
                                                this.windowProperties.getDecisionThreshold(),
                                                this.windowProperties.getDynamicWindowInOldModelsFlag(),
                                                this.windowProperties.getResizingPolicy(),
                                                this.indexOriginal,
                                                "old-retrieved classifier #" + this.indexOriginal);
                                tmpInternalWindow.reset();
                                oldModel.ConceptLearner.internalWindowEvaluator = tmpInternalWindow;
                            }
                        }
                    }
                    if (eventsLogFile != null && this.logLevel >= 1) {
                        logEvent(getWarningEvent());
                    }
                }
            } else if (eventsLogFile != null && this.logLevel >= 1) {
                logEvent(getWarningEvent());
            }

            createBkgModel();
            this.warningDetectionMethod = copyPreparedDetector(this.warningOption);
        }

        public void createBkgModel() {
            Classifier bkgClassifier = this.classifier.copy();
            bkgClassifier.resetLearning();

            BasicClassificationPerformanceEvaluator bkgEvaluator =
                    (BasicClassificationPerformanceEvaluator) this.evaluator.copy();
            bkgEvaluator.reset();

            RCARFWindowClassificationPerformanceEvaluator bkgInternalWindowEvaluator = null;
            if (this.useRecurringLearner) {
                bkgInternalWindowEvaluator = new RCARFWindowClassificationPerformanceEvaluator(
                        this.windowProperties.getSize(),
                        this.windowProperties.getIncrements(),
                        this.windowProperties.getMinSize(),
                        this.lastError,
                        this.windowProperties.getDecisionThreshold(),
                        true,
                        this.windowProperties.getResizingPolicy(),
                        this.indexOriginal,
                        "background classifier #" + this.indexOriginal);
                bkgInternalWindowEvaluator.reset();
            }

            this.bkgLearner = new RCARFBaseLearner(
                    this.indexOriginal,
                    bkgClassifier,
                    bkgEvaluator,
                    this.lastWarningOn,
                    this.useBkgLearner,
                    this.useDriftDetector,
                    this.driftDecisionMechanism,
                    this.driftOption,
                    this.warningOption,
                    true,
                    this.useRecurringLearner,
                    false,
                    this.windowProperties != null ? this.windowProperties.copy() : null,
                    bkgInternalWindowEvaluator,
                    this.logLevel);
        }

        /**
         * Ranks applicable Concept History classifiers against the background and active learners.
         *
         * @return {@code true} if the drift signal is filtered as a false alarm
         */
        public boolean selectNextActiveModel() {
            // Mode -k > 0: treat a drift signal without an active warning background learner as a false alarm.
            if (this.driftDecisionMechanism > 0 && this.bkgLearner == null) {
                return registerDriftFalseAlarm();
            }
            if (conceptHistory == null) {
                registerBkgDrift();
                return false;
            }

            synchronized (conceptHistory) {
                int indexOfBestRanked = -1;
                double errorOfBestRanked = -1.0;
                HashMap<Integer, Double> ranking = rankConceptHistoryClassifiers();
                if (!ranking.isEmpty()) {
                    indexOfBestRanked = getMinKey(ranking);
                    errorOfBestRanked = Collections.min(ranking.values());
                }

                // Mode -k 2: also filter as a false alarm if the active learner still outperforms both background and CH.
                if (this.driftDecisionMechanism == 2) {
                    if (this.bkgLearner != null && activeBetterThanBKGbaseClassifier()) {
                        if (!ranking.isEmpty() && !activeBetterThanCHbaseClassifier(errorOfBestRanked)) {
                            registerRecurringDrift(indexOfBestRanked);
                        } else {
                            return registerDriftFalseAlarm();
                        }
                    } else {
                        if (this.bkgLearner != null
                                && !ranking.isEmpty()
                                && chBetterOrEqualThanBkgClassifier(errorOfBestRanked)) {
                            registerRecurringDrift(indexOfBestRanked);
                        } else {
                            registerBkgDrift();
                        }
                    }
                } else {
                    if (this.bkgLearner != null
                            && !ranking.isEmpty()
                            && chBetterOrEqualThanBkgClassifier(errorOfBestRanked)) {
                        registerRecurringDrift(indexOfBestRanked);
                    } else {
                        registerBkgDrift();
                    }
                }
                return false;
            }
        }

        public HashMap<Integer, Double> rankConceptHistoryClassifiers() {
            HashMap<Integer, Double> chRanking = new HashMap<Integer, Double>();
            if (conceptHistory == null || conceptHistory.historyList == null) {
                return chRanking;
            }
            for (Concept auxConcept : conceptHistory.historyList.values()) {
                if (auxConcept.ConceptLearner.internalWindowEvaluator != null
                        && auxConcept.ConceptLearner.internalWindowEvaluator.containsIndex(this.indexOriginal)) {
                    chRanking.put(
                            auxConcept.getHistoryIndex(),
                            auxConcept.ConceptLearner.internalWindowEvaluator.getFractionIncorrectlyClassified(
                                    this.indexOriginal));
                }
            }
            return chRanking;
        }

        private Integer getMinKey(Map<Integer, Double> map) {
            Integer minKey = null;
            double minValue = Double.MAX_VALUE;
            for (Entry<Integer, Double> entry : map.entrySet()) {
                if (entry.getValue() < minValue) {
                    minValue = entry.getValue();
                    minKey = entry.getKey();
                }
            }
            return minKey;
        }

        public boolean activeBetterThanBKGbaseClassifier() {
            return this.evaluator.getFractionIncorrectlyClassified()
                    <= this.bkgLearner.internalWindowEvaluator.getFractionIncorrectlyClassified(
                            this.bkgLearner.indexOriginal);
        }

        public boolean activeBetterThanCHbaseClassifier(double bestFromCH) {
            return this.evaluator.getFractionIncorrectlyClassified() <= bestFromCH;
        }

        public boolean chBetterOrEqualThanBkgClassifier(double bestFromCH) {
            return bestFromCH
                    <= this.bkgLearner.internalWindowEvaluator.getFractionIncorrectlyClassified(
                            this.bkgLearner.indexOriginal);
        }

        /**
         * Legacy alias retained for backward compatibility; delegates to {@link #chBetterOrEqualThanBkgClassifier(double)}.
         */
        public boolean bkgBetterThanCHbaseClassifier(double bestFromCH) {
            return chBetterOrEqualThanBkgClassifier(bestFromCH);
        }

        public boolean registerDriftFalseAlarm() {
            if (eventsLogFile != null && this.logLevel >= 0) {
                logEvent(getFalseAlarmEvent());
            }
            return true;
        }

        public void registerRecurringDrift(Integer indexOfBestRanked) {
            Concept target = conceptHistory != null ? conceptHistory.historyList.get(indexOfBestRanked) : null;
            if (eventsLogFile != null && this.logLevel >= 0 && target != null) {
                logEvent(getRecurringDriftEvent(target));
            }
            RCARFBaseLearner extracted =
                    conceptHistory != null ? conceptHistory.extractConcept(indexOfBestRanked) : null;
            if (extracted != null) {
                this.bkgLearner = extracted;
            }
        }

        public void registerBkgDrift() {
            if (eventsLogFile != null && this.logLevel >= 0) {
                logEvent(getBkgDriftEvent());
            }
        }

        public double[] getVotesForInstance(Instance instance) {
            DoubleVector vote = new DoubleVector(this.classifier.getVotesForInstance(instance));
            return vote.getArrayRef();
        }

        public Event getTrainExampleEvent() {
            String[] eventLog = {
                String.valueOf(instancesSeen),
                "Train example",
                String.valueOf(this.indexOriginal),
                String.valueOf(this.evaluator.getPerformanceMeasurements()[1].getValue()),
                this.warningOption != null
                        ? this.warningOption.getValueAsCLIString().replace("ADWINChangeDetector -a ", "")
                        : "N/A",
                this.driftOption != null
                        ? this.driftOption.getValueAsCLIString().replace("ADWINChangeDetector -a ", "")
                        : "N/A",
                String.valueOf(this.createdOn),
                String.valueOf(this.evaluator.getFractionIncorrectlyClassified()),
                String.valueOf(this.useRecurringLearner && conceptHistory != null
                        ? conceptHistory.modelsOnWarning.size()
                        : "N/A"),
                String.valueOf(this.useRecurringLearner && conceptHistory != null
                        ? conceptHistory.getNumberOfActiveWarnings()
                        : "N/A"),
                String.valueOf(this.useRecurringLearner && conceptHistory != null
                        ? conceptHistory.modelsOnWarning
                        : "N/A"),
                "N/A",
                "N/A",
                "N/A"
            };
            return new Event(eventLog);
        }

        public Event getWarningEvent() {
            String[] warningLog = {
                String.valueOf(this.lastWarningOn),
                "WARNING-START",
                String.valueOf(this.indexOriginal),
                String.valueOf(this.evaluator.getPerformanceMeasurements()[1].getValue()),
                this.warningOption != null
                        ? this.warningOption.getValueAsCLIString().replace("ADWINChangeDetector -a ", "")
                        : "N/A",
                this.driftOption != null
                        ? this.driftOption.getValueAsCLIString().replace("ADWINChangeDetector -a ", "")
                        : "N/A",
                String.valueOf(this.createdOn),
                String.valueOf(this.evaluator.getFractionIncorrectlyClassified()),
                String.valueOf(this.useRecurringLearner && conceptHistory != null
                        ? conceptHistory.modelsOnWarning.size()
                        : "N/A"),
                String.valueOf(this.useRecurringLearner && conceptHistory != null
                        ? conceptHistory.getNumberOfActiveWarnings()
                        : "N/A"),
                String.valueOf(this.useRecurringLearner && conceptHistory != null
                        ? conceptHistory.modelsOnWarning
                        : "N/A"),
                this.useRecurringLearner && conceptHistory != null
                        ? conceptHistory.historyList.keySet().toString()
                        : "N/A",
                "N/A",
                "N/A"
            };
            return new Event(warningLog);
        }

        public Event getBkgDriftEvent() {
            String[] eventLog = {
                String.valueOf(this.lastDriftOn),
                "DRIFT TO BKG MODEL",
                String.valueOf(this.indexOriginal),
                String.valueOf(this.evaluator.getPerformanceMeasurements()[1].getValue()),
                this.warningOption != null
                        ? this.warningOption.getValueAsCLIString().replace("ADWINChangeDetector -a ", "")
                        : "N/A",
                this.driftOption != null
                        ? this.driftOption.getValueAsCLIString().replace("ADWINChangeDetector -a ", "")
                        : "N/A",
                String.valueOf(this.createdOn),
                String.valueOf(this.evaluator.getFractionIncorrectlyClassified()),
                String.valueOf(this.useRecurringLearner && conceptHistory != null
                        ? conceptHistory.modelsOnWarning.size()
                        : "N/A"),
                String.valueOf(this.useRecurringLearner && conceptHistory != null
                        ? conceptHistory.getNumberOfActiveWarnings()
                        : "N/A"),
                String.valueOf(this.useRecurringLearner && conceptHistory != null
                        ? conceptHistory.modelsOnWarning
                        : "N/A"),
                "N/A",
                "N/A",
                "N/A"
            };
            return new Event(eventLog);
        }

        public Event getRecurringDriftEvent(Concept target) {
            String[] eventLog = {
                String.valueOf(this.lastDriftOn),
                "RECURRING DRIFT",
                String.valueOf(this.indexOriginal),
                String.valueOf(this.evaluator.getPerformanceMeasurements()[1].getValue()),
                this.warningOption != null
                        ? this.warningOption.getValueAsCLIString().replace("ADWINChangeDetector -a ", "")
                        : "N/A",
                this.driftOption != null
                        ? this.driftOption.getValueAsCLIString().replace("ADWINChangeDetector -a ", "")
                        : "N/A",
                String.valueOf(this.createdOn),
                String.valueOf(this.evaluator.getFractionIncorrectlyClassified()),
                String.valueOf(this.useRecurringLearner && conceptHistory != null
                        ? conceptHistory.modelsOnWarning.size()
                        : "N/A"),
                String.valueOf(this.useRecurringLearner && conceptHistory != null
                        ? conceptHistory.getNumberOfActiveWarnings()
                        : "N/A"),
                String.valueOf(this.useRecurringLearner && conceptHistory != null
                        ? conceptHistory.modelsOnWarning
                        : "N/A"),
                "N/A",
                String.valueOf(target.ensembleIndex),
                String.valueOf(target.createdOn)
            };
            return new Event(eventLog);
        }

        public Event getFalseAlarmEvent() {
            String[] eventLog = {
                String.valueOf(this.lastDriftOn),
                "FALSE ALARM",
                String.valueOf(this.indexOriginal),
                String.valueOf(this.evaluator.getPerformanceMeasurements()[1].getValue()),
                this.warningOption != null
                        ? this.warningOption.getValueAsCLIString().replace("ADWINChangeDetector -a ", "")
                        : "N/A",
                this.driftOption != null
                        ? this.driftOption.getValueAsCLIString().replace("ADWINChangeDetector -a ", "")
                        : "N/A",
                String.valueOf(this.createdOn),
                String.valueOf(this.evaluator.getFractionIncorrectlyClassified()),
                String.valueOf(this.useRecurringLearner && conceptHistory != null
                        ? conceptHistory.modelsOnWarning.size()
                        : "N/A"),
                String.valueOf(this.useRecurringLearner && conceptHistory != null
                        ? conceptHistory.getNumberOfActiveWarnings()
                        : "N/A"),
                String.valueOf(this.useRecurringLearner && conceptHistory != null
                        ? conceptHistory.modelsOnWarning
                        : "N/A"),
                "N/A",
                "N/A",
                "N/A"
            };
            return new Event(eventLog);
        }
    }

    protected class TrainingRunnable implements Runnable, Callable<Integer> {
        private final RCARFBaseLearner learner;
        private final Instance instance;
        private final double weight;
        private final long instancesSeen;

        public TrainingRunnable(RCARFBaseLearner learner, Instance instance, double weight, long instancesSeen) {
            this.learner = learner;
            this.instance = instance;
            this.weight = weight;
            this.instancesSeen = instancesSeen;
        }

        @Override
        public void run() {
            this.learner.trainOnInstance(this.instance, this.weight, this.instancesSeen);
        }

        @Override
        public Integer call() {
            run();
            return 0;
        }
    }

    /**
     * Thread-safe per-ensemble Concept History with optional LUFO capacity cap.
     */
    public static class ConceptHistory implements Serializable {

        private static final long serialVersionUID = 1L;

        public ConcurrentHashMap<Integer, Concept> historyList = new ConcurrentHashMap<Integer, Concept>();
        public AtomicInteger lastID = new AtomicInteger(0);
        public int maxSize = 0;
        public ConcurrentHashMap<Integer, Boolean> modelsOnWarning = new ConcurrentHashMap<Integer, Boolean>();

        public ConceptHistory() {
            this(0);
        }

        public ConceptHistory(int maxSize) {
            this.maxSize = maxSize;
        }

        public synchronized void addConcept(Concept c) {
            // Evict the least-used concept (breaking ties by oldest historyIndex) when LUFO capacity (-n) is reached.
            if (this.maxSize > 0 && this.historyList.size() >= this.maxSize) {
                Integer victimKey = null;
                int minUses = Integer.MAX_VALUE;
                int oldestId = Integer.MAX_VALUE;
                for (Concept existing : this.historyList.values()) {
                    if (existing.timesUsed < minUses
                            || (existing.timesUsed == minUses && existing.historyIndex < oldestId)) {
                        minUses = existing.timesUsed;
                        oldestId = existing.historyIndex;
                        victimKey = existing.historyIndex;
                    }
                }
                if (victimKey != null) {
                    this.historyList.remove(victimKey);
                }
            }
            this.historyList.put(c.historyIndex, c);
        }

        public synchronized RCARFBaseLearner extractConcept(int key) {
            Concept removed = this.historyList.remove(key);
            if (removed == null) {
                return null;
            }
            removed.timesUsed++;
            RCARFBaseLearner learner = removed.getBaseLearner();
            learner.timesUsed = removed.timesUsed;
            return learner;
        }

        public int getNumberOfActiveWarnings() {
            int count = 0;
            for (Boolean value : this.modelsOnWarning.values()) {
                if (Boolean.TRUE.equals(value)) {
                    count++;
                }
            }
            return count;
        }

        public Set<Entry<Integer, Concept>> getConceptHistoryEntrySet() {
            return this.historyList.entrySet();
        }

        public int nextID() {
            return this.lastID.getAndIncrement();
        }
    }

    public static class Concept implements Serializable {

        private static final long serialVersionUID = 1L;

        protected int ensembleIndex;
        protected int historyIndex;
        protected long createdOn;
        protected long instancesSeen;
        protected double classifiedInstances;
        protected double errorBeforeWarning;
        protected int timesUsed = 0;
        public RCARFBaseLearner ConceptLearner;

        public Concept(
                RCARFBaseLearner conceptLearner,
                long createdOn,
                double classifiedInstances,
                long instancesSeen) {
            this.createdOn = createdOn;
            this.instancesSeen = instancesSeen;
            this.classifiedInstances = classifiedInstances;
            this.ensembleIndex = conceptLearner.indexOriginal;
            this.ConceptLearner = conceptLearner;
        }

        public void addHistoryID(int id) {
            this.historyIndex = id;
        }

        public int getEnsembleIndex() {
            return this.ensembleIndex;
        }

        public int getHistoryIndex() {
            return this.historyIndex;
        }

        public RCARFBaseLearner getBaseLearner() {
            return this.ConceptLearner;
        }

        public void setErrorBeforeWarning(double value) {
            this.errorBeforeWarning = value;
        }
    }

    public static class Window implements Serializable {

        private static final long serialVersionUID = 1L;

        int windowSize;
        int windowDefaultSize;
        int windowIncrements;
        int minWindowSize;
        double decisionThreshold;
        int windowResizePolicy;
        boolean backgroundDynamicWindowsFlag;
        boolean rememberWindowSize;

        public Window(
                int windowSize,
                int windowIncrements,
                int minWindowSize,
                double decisionThreshold,
                boolean rememberWindowSize,
                boolean backgroundDynamicWindowsFlag,
                int windowResizePolicy) {
            this.windowSize = windowSize;
            this.windowDefaultSize = windowSize;
            this.windowIncrements = windowIncrements;
            this.minWindowSize = minWindowSize;
            this.decisionThreshold = decisionThreshold;
            this.backgroundDynamicWindowsFlag = backgroundDynamicWindowsFlag;
            this.windowResizePolicy = windowResizePolicy;
            this.rememberWindowSize = rememberWindowSize;
        }

        public Window copy() {
            return new Window(
                    this.windowSize,
                    this.windowIncrements,
                    this.minWindowSize,
                    this.decisionThreshold,
                    this.rememberWindowSize,
                    this.backgroundDynamicWindowsFlag,
                    this.windowResizePolicy);
        }

        public int getSize() {
            return this.windowSize;
        }

        public void setSize(int windowSize) {
            this.windowSize = windowSize;
        }

        public int getIncrements() {
            return this.windowIncrements;
        }

        public void setIncrements(int windowIncrements) {
            this.windowIncrements = windowIncrements;
        }

        public int getDefaultSize() {
            return this.windowDefaultSize;
        }

        public void setDefaultSize(int windowDefaultSize) {
            this.windowDefaultSize = windowDefaultSize;
        }

        public int getMinSize() {
            return this.minWindowSize;
        }

        public void setMinSize(int minWindowSize) {
            this.minWindowSize = minWindowSize;
        }

        public double getDecisionThreshold() {
            return this.decisionThreshold;
        }

        public void setDecisionThreshold(double decisionThreshold) {
            this.decisionThreshold = decisionThreshold;
        }

        public boolean getRememberSizeFlag() {
            return this.rememberWindowSize;
        }

        public void setRememberSizeFlag(boolean flag) {
            this.rememberWindowSize = flag;
        }

        public int getResizingPolicy() {
            return this.windowResizePolicy;
        }

        public void setResizingPolicy(int value) {
            this.windowResizePolicy = value;
        }

        public boolean getDynamicWindowInOldModelsFlag() {
            return this.backgroundDynamicWindowsFlag;
        }

        public void setDynamicWindowInOldModelsFlag(boolean flag) {
            this.backgroundDynamicWindowsFlag = flag;
        }
    }

    public static class Event implements Serializable {

        private static final long serialVersionUID = 1L;

        String instanceNumber;
        String event;
        String affectedPosition;
        String votingWeight;
        String warningSetting;
        String driftSetting;
        String createdOn;
        String lastError;
        String numberOfModels;
        String numberOfActiveWarnings;
        String modelsOnWarning;
        String listOfApplicableConcepts;
        String recurringDriftToModelID;
        String driftToModelCreatedOn;

        public Event(String[] eventDetails) {
            this.instanceNumber = eventDetails[0];
            this.event = eventDetails[1];
            this.affectedPosition = eventDetails[2];
            this.votingWeight = eventDetails[3];
            this.warningSetting = eventDetails[4];
            this.driftSetting = eventDetails[5];
            this.createdOn = eventDetails[6];
            this.lastError = eventDetails[7];
            this.numberOfModels = eventDetails[8];
            this.numberOfActiveWarnings = eventDetails[9];
            this.modelsOnWarning = eventDetails[10];
            this.listOfApplicableConcepts = eventDetails[11];
            this.recurringDriftToModelID = eventDetails[12];
            this.driftToModelCreatedOn = eventDetails[13];
        }

        public String getInstanceNumber() {
            return this.instanceNumber;
        }

        public String getEvent() {
            return this.event;
        }

        public String getAffectedPosition() {
            return this.affectedPosition;
        }

        public String getVotingWeigth() {
            return this.votingWeight;
        }

        public String getWarningSetting() {
            return this.warningSetting;
        }

        public String getDriftSetting() {
            return this.driftSetting;
        }

        public String getCreatedOn() {
            return this.createdOn;
        }

        public String getLastError() {
            return this.lastError;
        }

        public String getNumberOfModels() {
            return this.numberOfModels;
        }

        public String getNumberOfActiveWarnings() {
            return this.numberOfActiveWarnings;
        }

        public String getModelsOnWarning() {
            return this.modelsOnWarning;
        }

        public String getListOfApplicableConcepts() {
            return this.listOfApplicableConcepts;
        }

        public String getRecurringDriftToModelID() {
            return this.recurringDriftToModelID;
        }

        public String getDriftToModelCreatedOn() {
            return this.driftToModelCreatedOn;
        }
    }

    public Event getEventHeaders() {
        String[] headers = {
            "instance_number",
            "event_type",
            "affected_position",
            "voting_weight",
            "warning_setting",
            "drift_setting",
            "affected_classifier_created_on",
            "error_percentage",
            "amount_of_models",
            "amount_of_active_warnings",
            "classifiers_on_warning",
            "applicable_concepts",
            "recurring_drift_to_history_id",
            "recurring_drift_to_classifier_created_on"
        };
        return new Event(headers);
    }

    public synchronized void logEvent(Event eventDetails) {
        if (this.eventsLogFile == null) {
            return;
        }
        this.eventsLogFile.println(String.join(
                ";",
                eventDetails.getInstanceNumber(),
                eventDetails.getEvent(),
                eventDetails.getAffectedPosition(),
                eventDetails.getVotingWeigth(),
                eventDetails.getWarningSetting(),
                eventDetails.getDriftSetting(),
                eventDetails.getCreatedOn(),
                eventDetails.getLastError(),
                eventDetails.getNumberOfModels(),
                eventDetails.getNumberOfActiveWarnings(),
                eventDetails.getModelsOnWarning(),
                eventDetails.getListOfApplicableConcepts(),
                eventDetails.getRecurringDriftToModelID(),
                eventDetails.getDriftToModelCreatedOn()));
        this.eventsLogFile.flush();
    }
}
