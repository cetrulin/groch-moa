/*
 *    IGNGSVM.java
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
package moa.classifiers.igngsvm;

import com.github.javacliparser.FlagOption;
import com.github.javacliparser.FloatOption;
import com.github.javacliparser.IntOption;
import com.yahoo.labs.samoa.instances.Instance;
import com.yahoo.labs.samoa.instances.SamoaToWekaInstanceConverter;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import moa.capabilities.CapabilitiesHandler;
import moa.capabilities.Capability;
import moa.capabilities.ImmutableCapabilities;
import moa.classifiers.AbstractClassifier;
import moa.classifiers.MultiClassClassifier;
import moa.clusterers.gng.GNG;
import moa.clusterers.gng.GUnit;
import moa.core.Measurement;
import moa.options.WEKAClassOption;
import weka.classifiers.Classifier;
import weka.classifiers.UpdateableClassifier;
import weka.core.DenseInstance;
import weka.core.Instances;

/**
 * Incremental Growing Neural Gas Support Vector Machine ({@code iGNGSVM}) for
 * MOA 2024.07.
 *
 * <p>Processes incoming stream blocks by fitting per-class Growing Neural Gas
 * ({@link GNG}) topologies, optionally balancing minority prototype counts via
 * SMOTE, merging inherited Support Vectors, pruning noisy prototypes with
 * Wilson's Edited Nearest-Neighbor rule (Wilson, 1972), and training a Weka SVM
 * ({@code SMO} by default, or {@code LibSVM} when present on the classpath).</p>
 *
 * <p>Reference: Andres L. Suarez-Cetrulo, Alejandro Cervantes. An online
 * classification algorithm for large scale data streams: iGNGSVM.
 * Neurocomputing, 262:67-76, 2017. DOI: 10.1016/j.neucom.2016.12.093.</p>
 *
 * @author Andres L. Suarez-Cetrulo (andres dot suarez-cetrulo at ucd dot ie)
 */
public class IGNGSVM extends AbstractClassifier implements MultiClassClassifier, CapabilitiesHandler {

    private static final long serialVersionUID = 1L;

    public IntOption blocksSizeOption = new IntOption(
            "blocksSize", 't', "Number of instances per training block when blocksMode = 0.", 10100, 2, Integer.MAX_VALUE);

    public IntOption blocksModeOption = new IntOption(
            "blocksMode",
            'T',
            "Block trigger mode (0: fixed block size, non-zero: trigger whenever attribute 0 changes value).",
            0,
            0,
            1);

    public IntOption lambdaOption = new IntOption(
            "lambda", 'l', "Number of GNG steps between unit insertions.", 100, 1, Integer.MAX_VALUE);

    public IntOption maxAgeOption = new IntOption(
            "maxAge", 'm', "Maximum GNG edge age before pruning.", 200, 1, Integer.MAX_VALUE);

    public FloatOption alfaOption = new FloatOption(
            "alfa", 'a', "Error reduction factor alpha upon GNG unit insertion.", 0.5, 0.0, 1.0);

    public FloatOption constantOption = new FloatOption(
            "d", 'd', "Global GNG error decay factor per step.", 0.995, 0.0, 1.0);

    public FloatOption BepsilonOption = new FloatOption(
            "epsilonB", 'Z', "Learning rate for the winning GNG unit.", 0.2, 0.0, 1.0);

    public FloatOption NepsilonOption = new FloatOption(
            "epsilonN", 'K', "Learning rate for direct neighbors of the winning GNG unit.", 0.006, 0.0, 1.0);

    public IntOption stoppingCriteriaOption = new IntOption(
            "stoppingCriteria",
            'c',
            "Fixed number of created GNG prototypes per class when stoppingMode = 0.",
            0,
            0,
            Integer.MAX_VALUE);

    public FloatOption stoppingModeOption = new FloatOption(
            "stoppingMode",
            'Q',
            "Target created GNG prototypes as a percentage of each class block (0 uses fixed stoppingCriteria).",
            20.0,
            0.0,
            100.0);

    public IntOption svInheritanceOption = new IntOption(
            "svInheritance",
            'e',
            "Support Vector inheritance mode (0: iGNGSVM1 post-GNG merge, 1: iGNGSVM2 pre-GNG merge, >1: disabled).",
            0,
            0,
            2);

    public IntOption smoteNeighborsOption = new IntOption(
            "smoteNeighbors", 'X', "Number of nearest neighbors in SMOTE (0 disables SMOTE).", 5, 0, Integer.MAX_VALUE);

    public FlagOption classAsAttributeOption = new FlagOption(
            "classAsFeature", 'C', "Include the class attribute as a feature in GNG topology training.");

    /**
     * Weka base classifier trained on each reduced block. Note that Weka {@code SMO}
     * normalizes features to {@code [0, 1]} internally by default ({@code -N 0}),
     * whereas {@code LibSVM} operates on unscaled features unless {@code -Z} is passed.
     * Weka {@code SMO} with a linear {@code PolyKernel} ({@code -E 1.0}) collapses
     * support vectors into primal weights; use a non-linear kernel (such as
     * {@code RBFKernel} or {@code PolyKernel -E 2.0}) or {@code LibSVM} when Support
     * Vector inheritance is enabled.
     */
    public WEKAClassOption baseLearnerOption = new WEKAClassOption(
            "baseLearner",
            'b',
            "Weka classifier trained on reduced prototype blocks.",
            Classifier.class,
            "weka.classifiers.functions.SMO -C 8.0 -K \"weka.classifiers.functions.supportVector.RBFKernel -G 1.0\"");

    public IntOption wilsonNeighborsOption = new IntOption(
            "wilsonNeighbors", 'n', "Number of nearest neighbors for Wilson Editing.", 3, 1, Integer.MAX_VALUE);

    public IntOption wilsonIterationsOption = new IntOption(
            "wilsonIterations", 'V', "Number of Wilson Editing passes per block (0 disables Wilson Editing).", 1, 0, Integer.MAX_VALUE);

    public IntOption wilsonModeOption = new IntOption(
            "wilsonMode",
            'M',
            "Wilson Editing scope (0: edit combined prototypes and SVs, 1: edit inherited SVs subpopulation against prototypes).",
            0,
            0,
            1);

    public IntOption consoleLogLevelOption = new IntOption(
            "consoleLogLevel", 'v', "Console verbosity level (0: silent, 1: block summary, 2: debug).", 0, 0, 2);

    public Classifier svm;

    private ArrayList<ArrayList<GUnit>> S;
    public ArrayList<GUnit> SV;

    protected int numberInstances;
    protected ArrayList<Instance> samoaBlockBuffer;
    protected Instances wekaHeader;
    protected SamoaToWekaInstanceConverter instanceConverter;

    protected boolean isClassificationEnabled;
    protected boolean isBufferStoring;
    protected double firstAttrBoundaryValue;
    private transient boolean warnedLinearSmo;

    @Override
    public String getPurposeString() {
        return "Incremental Growing Neural Gas Support Vector Machine (iGNGSVM) for evolving data streams.";
    }

    @Override
    public boolean isRandomizable() {
        return true;
    }

    @Override
    public ImmutableCapabilities defineImmutableCapabilities() {
        if (this.getClass() == IGNGSVM.class) {
            return new ImmutableCapabilities(Capability.VIEW_STANDARD, Capability.VIEW_LITE);
        }
        return new ImmutableCapabilities(Capability.VIEW_STANDARD);
    }

    @Override
    public void resetLearningImpl() {
        this.SV = new ArrayList<GUnit>();
        this.S = new ArrayList<ArrayList<GUnit>>();
        this.samoaBlockBuffer = new ArrayList<Instance>();
        this.wekaHeader = null;
        this.instanceConverter = new SamoaToWekaInstanceConverter();

        try {
            String[] options = weka.core.Utils.splitOptions(this.baseLearnerOption.getValueAsCLIString());
            createWekaClassifier(options);
        } catch (Exception e) {
            throw new IllegalArgumentException(
                    "Failed to initialize Weka baseLearner: " + this.baseLearnerOption.getValueAsCLIString(), e);
        }

        this.numberInstances = 0;
        this.isClassificationEnabled = false;
        this.isBufferStoring = true;
        this.warnedLinearSmo = false;
    }

    @Override
    public void trainOnInstanceImpl(Instance inst) {
        if (inst == null || inst.classIsMissing() || !hasFiniteFeatures(inst)) {
            return;
        }
        ensureConverterInitialized(inst);

        try {
            if (this.numberInstances == 0) {
                this.samoaBlockBuffer.clear();
                this.firstAttrBoundaryValue = inst.numAttributes() > 0 ? inst.value(0) : 0.0;
                if (this.svm instanceof UpdateableClassifier) {
                    this.svm.buildClassifier(new Instances(this.wekaHeader, 0));
                    this.isClassificationEnabled = true;
                } else {
                    this.isBufferStoring = true;
                }
            }
            this.numberInstances++;

            if (this.svm instanceof UpdateableClassifier) {
                weka.core.Instance wekaInst = toWekaInstance(inst);
                ((UpdateableClassifier) this.svm).updateClassifier(wekaInst);
                return;
            }

            if (this.isBufferStoring) {
                Instance copied = inst.copy();
                // Trigger block training either on attribute-0 boundary changes (-T 1) or at fixed block size (-T 0).
                if (this.blocksModeOption.getValue() != 0) {
                    if (copied.value(0) != this.firstAttrBoundaryValue) {
                        if (!this.samoaBlockBuffer.isEmpty()) {
                            processBlock(inst);
                        }
                        this.firstAttrBoundaryValue = copied.value(0);
                    }
                    this.samoaBlockBuffer.add(copied);
                } else {
                    this.samoaBlockBuffer.add(copied);
                    if (this.samoaBlockBuffer.size() >= this.blocksSizeOption.getValue()) {
                        processBlock(inst);
                    }
                }
            }
        } catch (Exception e) {
            if (this.consoleLogLevelOption.getValue() > 0) {
                System.err.println("IGNGSVM training error: " + e.getMessage());
            }
        }
    }

    private void processBlock(Instance templateSamoaInstance) throws Exception {
        List<Instance> blockSnapshot = new ArrayList<Instance>(this.samoaBlockBuffer);
        this.isBufferStoring = false;
        try {
            this.S.clear();

        // Partition buffered instances by class label while preserving encounter order.
        Map<Integer, List<Instance>> perClassSubsets = new LinkedHashMap<Integer, List<Instance>>();
        for (Instance sample : blockSnapshot) {
            int cls = (int) sample.classValue();
            List<Instance> bucket = perClassSubsets.get(cls);
            if (bucket == null) {
                bucket = new ArrayList<Instance>();
                perClassSubsets.put(cls, bucket);
            }
            bucket.add(sample.copy());
        }

        // SV inheritance mode 1 (iGNGSVM2): merge previous Support Vectors into per-class subsets before GNG.
        if (this.svInheritanceOption.getValue() == 1 && !this.SV.isEmpty()) {
            for (GUnit sv : this.SV) {
                Instance svSamoa = buildSamoaInstanceFromWeights(templateSamoaInstance, sv.w, sv.getLabel());
                int cls = sv.getLabel();
                List<Instance> bucket = perClassSubsets.get(cls);
                if (bucket == null) {
                    bucket = new ArrayList<Instance>();
                    perClassSubsets.put(cls, bucket);
                }
                bucket.add(svSamoa);
            }
        }

        List<Integer> classLabels = new ArrayList<Integer>(perClassSubsets.keySet());
        List<List<Instance>> classBlocks = new ArrayList<List<Instance>>(perClassSubsets.values());
        trainTopologies(classBlocks);

        // Convert per-class GNG prototype sets into per-class Weka datasets.
        List<Instances> perClassPrototypes = new ArrayList<Instances>(this.S.size());
        for (int i = 0; i < this.S.size(); i++) {
            Instances clsSet = new Instances(this.wekaHeader, this.S.get(i).size());
            int clsLabel = classLabels.get(i);
            for (GUnit unit : this.S.get(i)) {
                clsSet.add(buildWekaInstanceFromWeights(unit.w, clsLabel));
            }
            perClassPrototypes.add(clsSet);
        }

        // Balance minority prototype sets with SMOTE when enabled.
        int smoteK = this.smoteNeighborsOption.getValue();
        if (smoteK > 0 && perClassPrototypes.size() > 1) {
            int maxClassCount = 0;
            for (Instances clsSet : perClassPrototypes) {
                if (clsSet.numInstances() > maxClassCount) {
                    maxClassCount = clsSet.numInstances();
                }
            }
            Random rng = this.classifierRandom != null ? this.classifierRandom : new Random(1L);
            for (int i = 0; i < perClassPrototypes.size(); i++) {
                Instances clsSet = perClassPrototypes.get(i);
                if (clsSet.numInstances() > 0 && clsSet.numInstances() < maxClassCount) {
                    perClassPrototypes.set(i, applySmote(clsSet, maxClassCount - clsSet.numInstances(), smoteK, rng));
                }
            }
        }

        // Merge all per-class prototype sets into a single candidate training dataset.
        Instances combinedPrototypes = new Instances(this.wekaHeader, 0);
        for (Instances clsSet : perClassPrototypes) {
            for (int j = 0; j < clsSet.numInstances(); j++) {
                combinedPrototypes.add(clsSet.instance(j));
            }
        }

        // SV inheritance mode 0 (iGNGSVM1): combine current GNG prototypes with previous Support Vectors.
        Instances inheritedSVs = new Instances(this.wekaHeader, 0);
        if (this.svInheritanceOption.getValue() == 0 && !this.SV.isEmpty()) {
            for (GUnit sv : this.SV) {
                weka.core.Instance svInst = buildWekaInstanceFromWeights(sv.w, sv.getLabel());
                if (this.wilsonModeOption.getValue() == 0) {
                    combinedPrototypes.add(svInst);
                } else {
                    inheritedSVs.add(svInst);
                }
            }
        }

        // Apply Wilson's Edited Nearest-Neighbor noise filtering.
        int wilsonPasses = this.wilsonIterationsOption.getValue();
        int wilsonK = this.wilsonNeighborsOption.getValue();
        int wilsonMode = this.wilsonModeOption.getValue();
        if (wilsonPasses > 0) {
            if (wilsonMode == 1) {
                // Edit only the inherited SV subpopulation against the current prototypes, then union.
                int classesBefore = countDistinctClassesUnion(combinedPrototypes, inheritedSVs);
                Instances editedSVs = applyWilsonSubpopulation(combinedPrototypes, inheritedSVs, wilsonK);
                if (countDistinctClassesUnion(combinedPrototypes, editedSVs) >= Math.min(2, classesBefore)) {
                    inheritedSVs = editedSVs;
                }
                for (int i = 0; i < inheritedSVs.numInstances(); i++) {
                    combinedPrototypes.add(inheritedSVs.instance(i));
                }
            } else {
                for (int pass = 0; pass < wilsonPasses; pass++) {
                    combinedPrototypes = applyWilsonFullPopulation(combinedPrototypes, wilsonK);
                }
            }
        } else if (wilsonMode == 1 && inheritedSVs.numInstances() > 0) {
            for (int i = 0; i < inheritedSVs.numInstances(); i++) {
                combinedPrototypes.add(inheritedSVs.instance(i));
            }
        }

        if (combinedPrototypes.numInstances() == 0) {
            for (Instance fallback : blockSnapshot) {
                combinedPrototypes.add(toWekaInstance(fallback));
            }
        }

        // Train the base SVM on the edited prototype set and extract the updated Support Vectors.
        buildClassifier(combinedPrototypes);
        this.isClassificationEnabled = true;

        updateSupportVectors(combinedPrototypes);

        if (this.consoleLogLevelOption.getValue() >= 1) {
            System.out.println("IGNGSVM block trained at instance " + this.numberInstances
                    + " (prototypes=" + combinedPrototypes.numInstances()
                    + ", SVs=" + this.SV.size() + ")");
        }
        } finally {
            this.S.clear();
            this.samoaBlockBuffer.clear();
            this.isBufferStoring = true;
        }
    }

    private void trainTopologies(List<List<Instance>> classBlocks) {
        // Train one independent GNG topology per class block until its prototype budget is met.
        for (List<Instance> subset : classBlocks) {
            GNG gng = new GNG();
            gng.lambdaOption.setValue(this.lambdaOption.getValue());
            gng.alfaOption.setValue(this.alfaOption.getValue());
            gng.maxAgeOption.setValue(this.maxAgeOption.getValue());
            gng.constantOption.setValue(this.constantOption.getValue());
            gng.BepsilonOption.setValue(this.BepsilonOption.getValue());
            gng.NepsilonOption.setValue(this.NepsilonOption.getValue());
            gng.classAsAttributeOption.setValue(this.classAsAttributeOption.isSet());

            // Determine GNG prototype budget as a percentage of |subset| (-Q > 0) or a fixed count (-c).
            int targetCreated;
            if (this.stoppingModeOption.getValue() > 0.0) {
                int percentTarget = (int) ((this.stoppingModeOption.getValue() * (double) subset.size()) / 100.0);
                if (percentTarget >= 1) {
                    targetCreated = percentTarget;
                } else {
                    targetCreated = Math.max(1, this.stoppingCriteriaOption.getValue());
                }
            } else {
                targetCreated = Math.max(1, this.stoppingCriteriaOption.getValue());
            }
            gng.stoppingCriteriaOption.setValue(targetCreated);
            gng.resetLearning();
            gng.setKeepReceivedPatterns(false);

            // Feed class instances cyclically until targetCreated prototypes are inserted (or a single pass if degenerate).
            if (subset.size() == 1 || !hasAtLeastTwoDistinctVectors(subset)) {
                for (Instance sample : subset) {
                    gng.trainOnInstanceImpl(toCanonicalGngInstance(sample));
                }
            } else {
                int maxSteps = Math.max(
                        subset.size() * 2,
                        (targetCreated + 2) * Math.max(1, this.lambdaOption.getValue()) * 2);
                int steps = 0;
                int j = 0;
                while (gng.getNumberOfPrototypesCreated() < targetCreated && steps < maxSteps) {
                    gng.trainOnInstanceImpl(toCanonicalGngInstance(subset.get(j)));
                    steps++;
                    j++;
                    if (j >= subset.size()) {
                        j = 0;
                    }
                }
            }
            this.S.add(gng.getS());
        }
    }

    private Instance toCanonicalGngInstance(Instance sample) {
        int numAttrs = sample.numAttributes();
        boolean includeClass = this.classAsAttributeOption.isSet();
        if (sample.numValues() == numAttrs && (includeClass || sample.classIndex() == numAttrs - 1)) {
            return sample;
        }
        double[] packed = new double[numAttrs];
        if (includeClass) {
            for (int a = 0; a < numAttrs; a++) {
                packed[a] = sample.value(a);
            }
        } else {
            int classIdx = sample.classIndex();
            int pos = 0;
            for (int a = 0; a < numAttrs; a++) {
                if (a == classIdx) {
                    continue;
                }
                packed[pos++] = sample.value(a);
            }
            if (classIdx >= 0 && numAttrs > 0) {
                packed[numAttrs - 1] = sample.classValue();
            }
        }
        return new com.yahoo.labs.samoa.instances.DenseInstance(sample.weight(), packed);
    }

    private boolean hasAtLeastTwoDistinctVectors(List<Instance> subset) {
        if (subset.size() < 2) {
            return false;
        }
        double[] first = extractFeatureVector(subset.get(0));
        for (int i = 1; i < subset.size(); i++) {
            if (!Arrays.equals(first, extractFeatureVector(subset.get(i)))) {
                return true;
            }
        }
        return false;
    }

    private boolean hasFiniteFeatures(Instance inst) {
        int classIdx = inst.classIndex();
        boolean includeClass = this.classAsAttributeOption.isSet();
        for (int i = 0; i < inst.numAttributes(); i++) {
            if (!includeClass && i == classIdx) {
                continue;
            }
            if (!Double.isFinite(inst.value(i))) {
                return false;
            }
        }
        return true;
    }

    private double[] extractFeatureVector(Instance inst) {
        boolean includeClass = this.classAsAttributeOption.isSet();
        int classIdx = inst.classIndex();
        int len = includeClass ? inst.numAttributes() : inst.numAttributes() - 1;
        double[] vec = new double[len];
        int pos = 0;
        for (int a = 0; a < inst.numAttributes(); a++) {
            if (!includeClass && a == classIdx) {
                continue;
            }
            vec[pos++] = inst.value(a);
        }
        return vec;
    }

    private double[] extractWekaFeatureVector(weka.core.Instance inst) {
        boolean includeClass = this.classAsAttributeOption.isSet();
        int classIdx = inst.classIndex();
        int len = includeClass ? inst.numAttributes() : inst.numAttributes() - 1;
        double[] vec = new double[len];
        int pos = 0;
        for (int a = 0; a < inst.numAttributes(); a++) {
            if (!includeClass && a == classIdx) {
                continue;
            }
            vec[pos++] = inst.value(a);
        }
        return vec;
    }

    private Instance buildSamoaInstanceFromWeights(Instance template, double[] weights, int classLabel) {
        Instance out = template.copy();
        int classIdx = out.classIndex();
        boolean includeClass = this.classAsAttributeOption.isSet();
        int wPos = 0;
        for (int a = 0; a < out.numAttributes(); a++) {
            if (!includeClass && a == classIdx) {
                continue;
            }
            double rawVal = wPos < weights.length ? weights[wPos++] : 0.0;
            if (out.attribute(a).isNominal()) {
                int maxIdx = Math.max(0, out.attribute(a).numValues() - 1);
                rawVal = Math.max(0, Math.min(maxIdx, (int) Math.round(rawVal)));
            }
            out.setValue(a, rawVal);
        }
        out.setClassValue(classLabel);
        return out;
    }

    private weka.core.Instance buildWekaInstanceFromWeights(double[] weights, int classLabel) {
        int numAttrs = this.wekaHeader.numAttributes();
        int classIdx = this.wekaHeader.classIndex();
        boolean includeClass = this.classAsAttributeOption.isSet();
        double[] vals = new double[numAttrs];
        int wPos = 0;
        for (int a = 0; a < numAttrs; a++) {
            if (!includeClass && a == classIdx) {
                continue;
            }
            double rawVal = wPos < weights.length ? weights[wPos++] : 0.0;
            if (this.wekaHeader.attribute(a).isNominal()) {
                int maxIdx = Math.max(0, this.wekaHeader.attribute(a).numValues() - 1);
                rawVal = Math.max(0, Math.min(maxIdx, (int) Math.round(rawVal)));
            }
            vals[a] = rawVal;
        }
        vals[classIdx] = classLabel;
        DenseInstance inst = new DenseInstance(1.0, vals);
        inst.setDataset(this.wekaHeader);
        return inst;
    }

    private void ensureConverterInitialized(Instance inst) {
        if (this.instanceConverter == null) {
            this.instanceConverter = new SamoaToWekaInstanceConverter();
        }
        if (this.wekaHeader == null) {
            weka.core.Instance firstWeka = this.instanceConverter.wekaInstance(inst);
            this.wekaHeader = new Instances(firstWeka.dataset(), 0);
        }
    }

    private weka.core.Instance toWekaInstance(Instance inst) {
        ensureConverterInitialized(inst);
        weka.core.Instance converted = this.instanceConverter.wekaInstance(inst);
        converted.setDataset(this.wekaHeader);
        return converted;
    }

    /**
     * Generates {@code numToGenerate} synthetic minority prototypes via intra-class k-NN linear interpolation.
     */
    protected Instances applySmote(Instances minoritySet, int numToGenerate, int kNeighbors, Random rng) {
        Instances out = new Instances(minoritySet);
        int n = minoritySet.numInstances();
        if (n == 0 || numToGenerate <= 0) {
            return out;
        }
        if (n == 1) {
            for (int g = 0; g < numToGenerate; g++) {
                out.add((weka.core.Instance) minoritySet.instance(0).copy());
            }
            return out;
        }

        int kEff = Math.min(Math.max(1, kNeighbors), n - 1);
        double[][] coords = new double[n][];
        for (int i = 0; i < n; i++) {
            coords[i] = extractWekaFeatureVector(minoritySet.instance(i));
        }
        int clsLabel = (int) minoritySet.instance(0).classValue();

        for (int g = 0; g < numToGenerate; g++) {
            int baseIdx = g % n;
            int[] nn = findKNearestIndices(coords[baseIdx], coords, baseIdx, kEff);
            int chosenNeighbor = nn[rng.nextInt(nn.length)];
            double gap = rng.nextDouble();
            double[] synth = new double[coords[baseIdx].length];
            for (int d = 0; d < synth.length; d++) {
                synth[d] = coords[baseIdx][d] + gap * (coords[chosenNeighbor][d] - coords[baseIdx][d]);
            }
            out.add(buildWekaInstanceFromWeights(synth, clsLabel));
        }
        return out;
    }

    /**
     * Wilson Editing Mode 0: retains each sample whose strict majority among its k nearest neighbors shares its class.
     */
    protected Instances applyWilsonFullPopulation(Instances dataset, int kNeighbors) {
        int n = dataset.numInstances();
        if (n <= 1) {
            return dataset;
        }
        int kEff = Math.min(Math.max(1, kNeighbors), n - 1);
        double[][] coords = new double[n][];
        for (int i = 0; i < n; i++) {
            coords[i] = extractWekaFeatureVector(dataset.instance(i));
        }

        Instances reduced = new Instances(dataset, n);
        for (int i = 0; i < n; i++) {
            int[] nn = findKNearestIndices(coords[i], coords, i, kEff);
            int matches = 0;
            double targetClass = dataset.instance(i).classValue();
            for (int idx : nn) {
                if (dataset.instance(idx).classValue() == targetClass) {
                    matches++;
                }
            }
            if (matches > kEff / 2.0) {
                reduced.add(dataset.instance(i));
            }
        }
        // Preserve unedited set if noisy small blocks would prune every prototype or collapse to < 2 classes.
        return countDistinctClasses(reduced) >= Math.min(2, countDistinctClasses(dataset)) ? reduced : dataset;
    }

    /**
     * Wilson Editing Mode 1: filters only the inherited Support Vector subpopulation against reference prototypes.
     */
    protected Instances applyWilsonSubpopulation(Instances referenceSet, Instances subpopulation, int kNeighbors) {
        int nRef = referenceSet.numInstances();
        int nSub = subpopulation.numInstances();
        if (nRef == 0 || nSub == 0) {
            return new Instances(subpopulation, 0);
        }
        int kEff = Math.min(Math.max(1, kNeighbors), nRef);
        double[][] refCoords = new double[nRef][];
        for (int i = 0; i < nRef; i++) {
            refCoords[i] = extractWekaFeatureVector(referenceSet.instance(i));
        }

        Instances survivingSub = new Instances(subpopulation, nSub);
        for (int s = 0; s < nSub; s++) {
            double[] query = extractWekaFeatureVector(subpopulation.instance(s));
            int[] nn = findKNearestIndices(query, refCoords, -1, kEff);
            int matches = 0;
            double targetClass = subpopulation.instance(s).classValue();
            for (int idx : nn) {
                if (referenceSet.instance(idx).classValue() == targetClass) {
                    matches++;
                }
            }
            if (matches > kEff / 2.0) {
                survivingSub.add(subpopulation.instance(s));
            }
        }
        return survivingSub;
    }

    private int countDistinctClasses(Instances data) {
        Set<Integer> seen = new LinkedHashSet<Integer>();
        for (int i = 0; i < data.numInstances(); i++) {
            seen.add((int) data.instance(i).classValue());
        }
        return seen.size();
    }

    private int countDistinctClassesUnion(Instances first, Instances second) {
        Set<Integer> seen = new LinkedHashSet<Integer>();
        for (int i = 0; i < first.numInstances(); i++) {
            seen.add((int) first.instance(i).classValue());
        }
        for (int i = 0; i < second.numInstances(); i++) {
            seen.add((int) second.instance(i).classValue());
        }
        return seen.size();
    }

    private int[] findKNearestIndices(double[] query, double[][] pool, int excludeIdx, int k) {
        int[] bestIdx = new int[k];
        double[] bestDist = new double[k];
        Arrays.fill(bestIdx, -1);
        Arrays.fill(bestDist, Double.POSITIVE_INFINITY);

        for (int i = 0; i < pool.length; i++) {
            if (i == excludeIdx) {
                continue;
            }
            double distSq = GUnit.distSquared(query, pool[i]);
            if (distSq < bestDist[k - 1]) {
                int pos = k - 1;
                while (pos > 0 && distSq < bestDist[pos - 1]) {
                    bestDist[pos] = bestDist[pos - 1];
                    bestIdx[pos] = bestIdx[pos - 1];
                    pos--;
                }
                bestDist[pos] = distSq;
                bestIdx[pos] = i;
            }
        }
        return bestIdx;
    }

    /**
     * Extracts Support Vectors from Weka {@code SMO} or {@code LibSVM} models into {@link #SV}.
     */
    private void updateSupportVectors(Instances trainingSet) {
        ArrayList<GUnit> priorSV = new ArrayList<GUnit>(this.SV);
        this.SV.clear();
        if (this.svm == null || trainingSet == null || trainingSet.numInstances() == 0) {
            return;
        }

        // Weka SMO: inspect BinarySMO[][] m_classifiers -> m_supportVectors (or m_alpha > 0).
        if (!extractSupportVectorsFromSMO(trainingSet)) {
            // Weka LibSVM (when present on classpath): inspect m_Model -> label, nSV, sparse svm_node[][] SV.
            extractSupportVectorsFromLibSVM(trainingSet);
        }

        if (this.SV.isEmpty() && !priorSV.isEmpty() && countDistinctClasses(trainingSet) < 2) {
            this.SV.addAll(priorSV);
        }
    }

    private boolean extractSupportVectorsFromSMO(Instances trainingSet) {
        try {
            Field classifiersField = findField(this.svm.getClass(), "m_classifiers");
            if (classifiersField == null) {
                return false;
            }
            classifiersField.setAccessible(true);
            Object[][] binaryGrid = (Object[][]) classifiersField.get(this.svm);
            if (binaryGrid == null) {
                return false;
            }

            boolean checksTurnedOff = Boolean.TRUE.equals(getField(this.svm, "m_checksTurnedOff"));
            Number seedObj = (Number) getField(this.svm, "m_randomSeed");
            int smoSeed = seedObj != null ? seedObj.intValue() : 1;

            int numClasses = trainingSet.numClasses();
            ArrayList<weka.core.Attribute> idxAttr = new ArrayList<weka.core.Attribute>(1);
            idxAttr.add(new weka.core.Attribute("origIdx"));
            Instances idxHeader = new Instances("idx", idxAttr, 0);
            Instances[] subsets = new Instances[numClasses];
            for (int c = 0; c < numClasses; c++) {
                subsets[c] = new Instances(idxHeader, trainingSet.numInstances());
            }

            int nTrain = trainingSet.numInstances();
            for (int orig = 0; orig < nTrain; orig++) {
                weka.core.Instance row = trainingSet.instance(orig);
                if (!checksTurnedOff && (row.classIsMissing() || row.weight() <= 0.0)) {
                    continue;
                }
                int cls = (int) row.classValue();
                if (cls >= 0 && cls < numClasses) {
                    subsets[cls].add(new DenseInstance(1.0, new double[] {orig}));
                }
            }

            Random rand = new Random(smoSeed);
            Set<Integer> svIndices = new LinkedHashSet<Integer>();
            boolean linearKernelSeen = Boolean.TRUE.equals(getField(this.svm, "m_KernelIsLinear"));
            for (int i = 0; i < numClasses; i++) {
                for (int j = i + 1; j < numClasses; j++) {
                    Instances pair =
                            new Instances(idxHeader, subsets[i].numInstances() + subsets[j].numInstances());
                    for (int k = 0; k < subsets[i].numInstances(); k++) {
                        pair.add(subsets[i].instance(k));
                    }
                    for (int k = 0; k < subsets[j].numInstances(); k++) {
                        pair.add(subsets[j].instance(k));
                    }
                    pair.compactify();
                    pair.randomize(rand);

                    if (i >= binaryGrid.length || binaryGrid[i] == null || j >= binaryGrid[i].length) {
                        continue;
                    }
                    Object binSmo = binaryGrid[i][j];
                    if (binSmo == null) {
                        continue;
                    }

                    int nPair = pair.numInstances();
                    Field svSetField = findField(binSmo.getClass(), "m_supportVectors");
                    Object svSet = null;
                    if (svSetField != null) {
                        svSetField.setAccessible(true);
                        svSet = svSetField.get(binSmo);
                    }
                    if (svSet != null) {
                        Method getNext = svSet.getClass().getMethod("getNext", int.class);
                        int idx = (Integer) getNext.invoke(svSet, -1);
                        while (idx != -1) {
                            if (idx >= 0 && idx < nPair) {
                                svIndices.add((int) pair.instance(idx).value(0));
                            }
                            idx = (Integer) getNext.invoke(svSet, idx);
                        }
                    } else {
                        Field alphaField = findField(binSmo.getClass(), "m_alpha");
                        if (alphaField != null) {
                            alphaField.setAccessible(true);
                            double[] alphas = (double[]) alphaField.get(binSmo);
                            if (alphas != null) {
                                int limit = Math.min(alphas.length, nPair);
                                for (int idx = 0; idx < limit; idx++) {
                                    if (alphas[idx] > 0.0) {
                                        svIndices.add((int) pair.instance(idx).value(0));
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if (svIndices.isEmpty()
                    && linearKernelSeen
                    && this.svInheritanceOption.getValue() <= 1
                    && !this.warnedLinearSmo) {
                this.warnedLinearSmo = true;
                System.err.println(
                        "IGNGSVM warning: Weka SMO with linear PolyKernel (-E 1.0) discards individual support vectors; "
                                + "configure a non-linear kernel (e.g. RBFKernel) or LibSVM when SV inheritance is enabled.");
            }
            for (int origIdx : svIndices) {
                weka.core.Instance svInst = trainingSet.instance(origIdx);
                this.SV.add(new GUnit(extractWekaFeatureVector(svInst), (int) svInst.classValue()));
            }
            return true;
        } catch (Exception e) {
            return false;
        }
    }

    private void extractSupportVectorsFromLibSVM(Instances trainingSet) {
        try {
            Field modelField = findField(this.svm.getClass(), "m_Model");
            if (modelField == null) {
                return;
            }
            modelField.setAccessible(true);
            Object libSvmModel = modelField.get(this.svm);
            if (libSvmModel == null) {
                return;
            }

            int[] label = (int[]) getField(libSvmModel, "label");
            int[] nSV = (int[]) getField(libSvmModel, "nSV");
            Object[][] svNodes = (Object[][]) getField(libSvmModel, "SV");
            if (label == null || nSV == null || svNodes == null) {
                return;
            }

            weka.filters.Filter ntb = (weka.filters.Filter) getField(this.svm, "m_NominalToBinary");
            weka.filters.Filter flt = (weka.filters.Filter) getField(this.svm, "m_Filter");
            if (ntb != null || flt != null) {
                weka.filters.Filter rmv = Boolean.TRUE.equals(getField(this.svm, "m_noReplaceMissingValues"))
                        ? null
                        : (weka.filters.Filter) getField(this.svm, "m_ReplaceMissingValues");
                int nTrain = trainingSet.numInstances();
                double[][] filteredTrain = new double[nTrain][];
                int filteredAttrs = 0;
                for (int k = 0; k < nTrain; k++) {
                    weka.core.Instance curr = (weka.core.Instance) trainingSet.instance(k).copy();
                    if (rmv != null) {
                        rmv.input(curr);
                        rmv.batchFinished();
                        curr = rmv.output();
                    }
                    if (ntb != null) {
                        ntb.input(curr);
                        ntb.batchFinished();
                        curr = ntb.output();
                    }
                    if (flt != null) {
                        flt.input(curr);
                        flt.batchFinished();
                        curr = flt.output();
                    }
                    filteredAttrs = curr.numAttributes();
                    int fClassIdx = curr.classIndex();
                    double[] fVec = new double[filteredAttrs];
                    for (int a = 0; a < filteredAttrs; a++) {
                        if (a != fClassIdx && !curr.isMissing(a)) {
                            fVec[a] = curr.value(a);
                        }
                    }
                    filteredTrain[k] = fVec;
                }

                boolean[] used = new boolean[nTrain];
                for (int i = 0; i < svNodes.length; i++) {
                    int svClass = resolveLibSvmClass(i, nSV, label);
                    double[] svFiltered = new double[filteredAttrs];
                    for (int j = 0; j < svNodes[i].length; j++) {
                        Object node = svNodes[i][j];
                        int attrIdx = ((Number) getField(node, "index")).intValue() - 1;
                        if (attrIdx >= 0 && attrIdx < filteredAttrs) {
                            svFiltered[attrIdx] = ((Number) getField(node, "value")).doubleValue();
                        }
                    }
                    int bestIdx = matchFilteredTrainingRow(svFiltered, svClass, trainingSet, filteredTrain, used);
                    if (bestIdx >= 0) {
                        used[bestIdx] = true;
                        weka.core.Instance origInst = trainingSet.instance(bestIdx);
                        this.SV.add(new GUnit(extractWekaFeatureVector(origInst), svClass));
                    }
                }
                return;
            }

            int numAttrs = trainingSet.numAttributes();
            int classIdx = trainingSet.classIndex();
            boolean includeClass = this.classAsAttributeOption.isSet();
            int vecLen = includeClass ? numAttrs : numAttrs - 1;

            for (int i = 0; i < svNodes.length; i++) {
                int svClass = resolveLibSvmClass(i, nSV, label);
                double[] dense = new double[vecLen];
                if (includeClass && classIdx >= 0 && classIdx < vecLen) {
                    dense[classIdx] = svClass;
                }
                for (int j = 0; j < svNodes[i].length; j++) {
                    Object node = svNodes[i][j];
                    int oneBasedAttr = ((Number) getField(node, "index")).intValue();
                    double val = ((Number) getField(node, "value")).doubleValue();
                    int attrIdx = oneBasedAttr - 1;
                    if (attrIdx < 0 || attrIdx >= numAttrs) {
                        continue;
                    }
                    if (!includeClass && attrIdx == classIdx) {
                        continue;
                    }
                    int slot = (!includeClass && attrIdx > classIdx) ? (attrIdx - 1) : attrIdx;
                    if (slot >= 0 && slot < vecLen) {
                        dense[slot] = val;
                    }
                }
                this.SV.add(new GUnit(dense, svClass));
            }
        } catch (Exception ignored) {
            // Non-SVM Weka classifiers without SV introspection leave SV empty.
        }
    }

    private int resolveLibSvmClass(int svIndex, int[] nSV, int[] label) {
        int offset = 0;
        for (int c = 0; c < nSV.length; c++) {
            if (svIndex < offset + nSV[c]) {
                return label[c];
            }
            offset += nSV[c];
        }
        return 0;
    }

    private int matchFilteredTrainingRow(
            double[] svFiltered, int svClass, Instances trainingSet, double[][] filteredTrain, boolean[] used) {
        int bestUnused = -1;
        double bestUnusedDist = Double.POSITIVE_INFINITY;
        int bestAny = -1;
        double bestAnyDist = Double.POSITIVE_INFINITY;
        for (int k = 0; k < filteredTrain.length; k++) {
            weka.core.Instance cand = trainingSet.instance(k);
            if (cand.classIsMissing() || (int) cand.classValue() != svClass) {
                continue;
            }
            double distSq = GUnit.distSquared(svFiltered, filteredTrain[k]);
            if (distSq < bestAnyDist) {
                bestAnyDist = distSq;
                bestAny = k;
            }
            if (!used[k] && distSq < bestUnusedDist) {
                bestUnusedDist = distSq;
                bestUnused = k;
                if (distSq == 0.0) {
                    return k;
                }
            }
        }
        return bestUnused >= 0 ? bestUnused : bestAny;
    }

    private Field findField(Class<?> cls, String name) {
        Class<?> curr = cls;
        while (curr != null) {
            try {
                return curr.getDeclaredField(name);
            } catch (NoSuchFieldException e) {
                curr = curr.getSuperclass();
            }
        }
        return null;
    }

    @Override
    public double[] getVotesForInstance(Instance inst) {
        int numClasses = inst.numClasses();
        double[] votes = new double[numClasses];

        if (!this.isClassificationEnabled || this.svm == null) {
            if (numClasses > 0) {
                Arrays.fill(votes, 1.0 / numClasses);
            }
            return votes;
        }

        try {
            votes = this.svm.distributionForInstance(toWekaInstance(inst));
        } catch (Exception e) {
            if (numClasses > 0) {
                Arrays.fill(votes, 1.0 / numClasses);
            }
        }
        return votes;
    }

    public void buildClassifier(Instances trainingData) throws Exception {
        if (!(this.svm instanceof UpdateableClassifier)) {
            String[] options = weka.core.Utils.splitOptions(this.baseLearnerOption.getValueAsCLIString());
            createWekaClassifier(options);
            this.svm.buildClassifier(trainingData);
            this.isBufferStoring = false;
        }
    }

    public void createWekaClassifier(String[] options) throws Exception {
        String classifierName = options[0];
        String[] newoptions = options.clone();
        newoptions[0] = "";
        this.svm = weka.classifiers.AbstractClassifier.forName(classifierName, newoptions);
    }

    protected Object getField(Object o, String name) {
        if (o == null) {
            return null;
        }
        try {
            Field f = findField(o.getClass(), name);
            if (f == null) {
                return null;
            }
            f.setAccessible(true);
            return f.get(o);
        } catch (Exception e) {
            return null;
        }
    }

    @Override
    public void getModelDescription(StringBuilder out, int indent) {
        out.append("iGNGSVM by Andres L. Suarez-Cetrulo");
        if (this.svm != null) {
            out.append(". ").append(this.svm.toString());
        }
    }

    @Override
    protected Measurement[] getModelMeasurementsImpl() {
        return new Measurement[] {
            new Measurement("retained support vectors", this.SV != null ? this.SV.size() : 0)
        };
    }
}
