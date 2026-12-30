/*
 *    AdaptiveRandomForestNoBagging.java
 *
 *    @author Heitor Murilo Gomes (heitor_murilo_gomes at yahoo dot com dot br)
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
import com.yahoo.labs.samoa.instances.Instance;
import java.io.Serializable;
import moa.capabilities.CapabilitiesHandler;
import moa.capabilities.Capability;
import moa.capabilities.ImmutableCapabilities;
import moa.classifiers.AbstractClassifier;
import moa.classifiers.MultiClassClassifier;
import moa.classifiers.core.driftdetection.ChangeDetector;
import moa.classifiers.trees.ARFHoeffdingTree;
import moa.core.DoubleVector;
import moa.core.InstanceExample;
import moa.core.Measurement;
import moa.evaluation.BasicClassificationPerformanceEvaluator;
import moa.options.ClassOption;

/**
 * Single-tree ({@code -s 1} by default) baseline variant of Adaptive Random
 * Forest (ARF) with Poisson resampling disabled so the base
 * {@link ARFHoeffdingTree} trains with unit weight on each incoming instance
 * while retaining ARF feature-subspace splits and warning/background drift
 * replacement. Without Poisson resampling, setting {@code -s > 1} clones
 * identical initial tree seeds across slots rather than diversifying members.
 *
 * <p>Reference: Heitor Murilo Gomes, Albert Bifet, Jesse Read, Jean Paul Barddal,
 * Fabricio Enembreck, Bernhard Pfahringer, Geoff Holmes, Talel Abdessalem.
 * Adaptive random forests for evolving data stream classification.
 * Machine Learning, 106(9-10):1469-1495, 2017.</p>
 *
 * @author Heitor Murilo Gomes
 * @author Andres L. Suarez-Cetrulo (andres dot suarez-cetrulo at ucd dot ie)
 */
public class AdaptiveRandomForestNoBagging extends AbstractClassifier
        implements MultiClassClassifier, CapabilitiesHandler {

    private static final long serialVersionUID = 1L;

    @Override
    public String getPurposeString() {
        return "Adaptive Random Forest variant without Poisson resampling (unit instance weights).";
    }

    public ClassOption treeLearnerOption = new ClassOption(
            "treeLearner", 'l', "Random Forest Tree.", ARFHoeffdingTree.class, "ARFHoeffdingTree -e 2000000 -g 50 -c 0.01");

    public IntOption ensembleSizeOption = new IntOption(
            "ensembleSize",
            's',
            "The number of trees (intended for -s 1; without Poisson resampling, -s > 1 clones identical tree seeds).",
            1,
            1,
            Integer.MAX_VALUE);

    public MultiChoiceOption mFeaturesModeOption = new MultiChoiceOption(
            "mFeaturesMode",
            'o',
            "Defines how m, defined by mFeaturesPerTreeSize, is interpreted. M represents the total number of features.",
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
            "Number of features considered at each split. Negative values correspond to M - m.",
            2,
            Integer.MIN_VALUE,
            Integer.MAX_VALUE);

    public FloatOption lambdaOption = new FloatOption(
            "lambda", 'a', "Retained for CLI compatibility with ARF (unused when resampling is disabled).", 6.0, 1.0, Float.MAX_VALUE);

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
            "disableDriftDetection", 'u', "Disable per-tree drift detection and background learners.");

    public FlagOption disableBackgroundLearnerOption = new FlagOption(
            "disableBackgroundLearner", 'q', "Disable background learners (reset tree immediately on drift).");

    protected static final int FEATURES_M = 0;
    protected static final int FEATURES_SQRT = 1;
    protected static final int FEATURES_SQRT_INV = 2;
    protected static final int FEATURES_PERCENT = 3;

    protected ARFBaseLearner[] ensemble;
    protected long instancesSeen;
    protected int subspaceSize;
    protected BasicClassificationPerformanceEvaluator evaluator;

    @Override
    public void resetLearningImpl() {
        this.ensemble = null;
        this.subspaceSize = 0;
        this.instancesSeen = 0;
        this.evaluator = new BasicClassificationPerformanceEvaluator();
    }

    @Override
    public void trainOnInstanceImpl(Instance instance) {
        ++this.instancesSeen;
        if (this.ensemble == null) {
            initEnsemble(instance);
        }

        for (int i = 0; i < this.ensemble.length; i++) {
            DoubleVector vote = new DoubleVector(this.ensemble[i].getVotesForInstance(instance));
            InstanceExample example = new InstanceExample(instance);
            this.ensemble[i].evaluator.addResult(example, vote.getArrayRef());
            this.ensemble[i].trainOnInstance(instance, 1.0, this.instancesSeen);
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
        out.append("AdaptiveRandomForestNoBagging (trees=")
                .append(this.ensembleSizeOption.getValue())
                .append(')');
    }

    @Override
    protected Measurement[] getModelMeasurementsImpl() {
        return null;
    }

    @Override
    public ImmutableCapabilities defineImmutableCapabilities() {
        if (this.getClass() == AdaptiveRandomForestNoBagging.class) {
            return new ImmutableCapabilities(Capability.VIEW_STANDARD, Capability.VIEW_LITE);
        }
        return new ImmutableCapabilities(Capability.VIEW_STANDARD);
    }

    protected void initEnsemble(Instance instance) {
        int ensembleSize = this.ensembleSizeOption.getValue();
        this.ensemble = new ARFBaseLearner[ensembleSize];

        BasicClassificationPerformanceEvaluator classificationEvaluator = new BasicClassificationPerformanceEvaluator();
        this.subspaceSize = this.mFeaturesPerTreeSizeOption.getValue();

        // Compute feature subspace size m from mFeaturesModeOption and mFeaturesPerTreeSizeOption (negative % means 100% - |m|).
        int n = instance.numAttributes() - 1;
        switch (this.mFeaturesModeOption.getChosenIndex()) {
            case AdaptiveRandomForestNoBagging.FEATURES_SQRT:
                this.subspaceSize = (int) Math.round(Math.sqrt(n)) + 1;
                break;
            case AdaptiveRandomForestNoBagging.FEATURES_SQRT_INV:
                this.subspaceSize = n - (int) Math.round(Math.sqrt(n) + 1);
                break;
            case AdaptiveRandomForestNoBagging.FEATURES_PERCENT:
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

        ARFHoeffdingTree treeLearner = (ARFHoeffdingTree) getPreparedClassOption(this.treeLearnerOption);
        treeLearner.resetLearning();

        for (int i = 0; i < ensembleSize; ++i) {
            treeLearner.subspaceSizeOption.setValue(this.subspaceSize);
            this.ensemble[i] = new ARFBaseLearner(
                    i,
                    (ARFHoeffdingTree) treeLearner.copy(),
                    (BasicClassificationPerformanceEvaluator) classificationEvaluator.copy(),
                    this.instancesSeen,
                    !this.disableBackgroundLearnerOption.isSet(),
                    !this.disableDriftDetectionOption.isSet(),
                    this.driftDetectionMethodOption,
                    this.warningDetectionMethodOption,
                    false);
        }
    }

    protected final class ARFBaseLearner implements Serializable {

        private static final long serialVersionUID = 1L;

        public int indexOriginal;
        public long createdOn;
        public long lastDriftOn;
        public long lastWarningOn;
        public ARFHoeffdingTree classifier;
        public boolean isBackgroundLearner;

        protected ClassOption driftOption;
        protected ClassOption warningOption;

        protected ChangeDetector driftDetectionMethod;
        protected ChangeDetector warningDetectionMethod;

        public boolean useBkgLearner;
        public boolean useDriftDetector;

        protected ARFBaseLearner bkgLearner;
        public BasicClassificationPerformanceEvaluator evaluator;
        protected int numberOfDriftsDetected;
        protected int numberOfWarningsDetected;

        public ARFBaseLearner(
                int indexOriginal,
                ARFHoeffdingTree classifier,
                BasicClassificationPerformanceEvaluator evaluatorInstantiated,
                long instancesSeen,
                boolean useBkgLearner,
                boolean useDriftDetector,
                ClassOption driftOption,
                ClassOption warningOption,
                boolean isBackgroundLearner) {
            this.indexOriginal = indexOriginal;
            this.createdOn = instancesSeen;
            this.lastDriftOn = 0;
            this.lastWarningOn = 0;

            this.classifier = classifier;
            this.evaluator = evaluatorInstantiated;
            this.useBkgLearner = useBkgLearner;
            this.useDriftDetector = useDriftDetector;

            this.numberOfDriftsDetected = 0;
            this.numberOfWarningsDetected = 0;
            this.isBackgroundLearner = isBackgroundLearner;

            if (this.useDriftDetector) {
                this.driftOption = driftOption;
                this.driftDetectionMethod = ((ChangeDetector) getPreparedClassOption(this.driftOption)).copy();
            }

            if (this.useBkgLearner) {
                this.warningOption = warningOption;
                this.warningDetectionMethod = ((ChangeDetector) getPreparedClassOption(this.warningOption)).copy();
            }
        }

        public void reset() {
            // Promote the prepared background tree if a warning learner exists; otherwise reset in place.
            if (this.useBkgLearner && this.bkgLearner != null) {
                this.classifier = this.bkgLearner.classifier;
                this.driftDetectionMethod = this.bkgLearner.driftDetectionMethod;
                this.warningDetectionMethod = this.bkgLearner.warningDetectionMethod;
                this.evaluator = this.bkgLearner.evaluator;
                this.createdOn = this.bkgLearner.createdOn;
                this.bkgLearner = null;
            } else {
                this.classifier.resetLearning();
                this.createdOn = instancesSeen;
                this.driftDetectionMethod = ((ChangeDetector) getPreparedClassOption(this.driftOption)).copy();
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

            // Background trees do not spawn nested warning/drift detectors.
            if (this.useDriftDetector && !this.isBackgroundLearner) {
                boolean correctlyClassifies = this.classifier.correctlyClassifies(instance);
                if (this.useBkgLearner) {
                    this.warningDetectionMethod.input(correctlyClassifies ? 0 : 1);
                    if (this.warningDetectionMethod.getChange()) {
                        this.lastWarningOn = instancesSeen;
                        this.numberOfWarningsDetected++;

                        // Spawn a fresh background tree and reset the active warning detector.
                        ARFHoeffdingTree bkgClassifier = (ARFHoeffdingTree) this.classifier.copy();
                        bkgClassifier.resetLearning();

                        BasicClassificationPerformanceEvaluator bkgEvaluator =
                                (BasicClassificationPerformanceEvaluator) this.evaluator.copy();
                        bkgEvaluator.reset();

                        this.bkgLearner = new ARFBaseLearner(
                                this.indexOriginal,
                                bkgClassifier,
                                bkgEvaluator,
                                instancesSeen,
                                this.useBkgLearner,
                                this.useDriftDetector,
                                this.driftOption,
                                this.warningOption,
                                true);

                        this.warningDetectionMethod =
                                ((ChangeDetector) getPreparedClassOption(this.warningOption)).copy();
                    }
                }

                // Replace the active tree on confirmed drift.
                this.driftDetectionMethod.input(correctlyClassifies ? 0 : 1);
                if (this.driftDetectionMethod.getChange()) {
                    this.lastDriftOn = instancesSeen;
                    this.numberOfDriftsDetected++;
                    this.reset();
                }
            }
        }

        public double[] getVotesForInstance(Instance instance) {
            return this.classifier.getVotesForInstance(instance);
        }

        public void getDescription(StringBuilder sb, int indent) {
        }
    }
}
