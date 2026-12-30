/*
 *    RCARFWindowClassificationPerformanceEvaluator.java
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
package moa.evaluation;

import com.github.javacliparser.FlagOption;
import com.github.javacliparser.FloatOption;
import com.github.javacliparser.IntOption;
import com.yahoo.labs.samoa.instances.Instance;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map.Entry;
import moa.core.Example;
import moa.core.Measurement;
import moa.core.Utils;

/**
 * Classification performance evaluator supporting dynamically resized comparison
 * windows (policies {@code 0..2}) used by {@link moa.classifiers.meta.RCARF} and
 * {@link moa.classifiers.meta.EvolvingRCARF} during drift warning intervals.
 *
 * @author Andres L. Suarez-Cetrulo (andres dot suarez-cetrulo at ucd dot ie)
 * @version $Revision: 1 $
 */
public class RCARFWindowClassificationPerformanceEvaluator extends BasicClassificationPerformanceEvaluator {

    private static final long serialVersionUID = 1L;
    public static int dynamicEstimatorID = 0;

    private static synchronized int nextEstimatorId() {
        dynamicEstimatorID = dynamicEstimatorID + 1;
        return dynamicEstimatorID;
    }

    int indexPos;

    public IntOption widthOption = new IntOption("width", 'w', "Size of Window", 10);
    public IntOption defaultWidthOption = new IntOption("defaultWidth", 'd', "Default Size of Window", 10);
    public IntOption widthIncrementsOption = new IntOption("increments", 'i', "Increments in Size of Window", 1);
    public IntOption minWidthOption = new IntOption("minWidth", 'm', "Minimum Size of Window", 5);
    public FlagOption backgroundDynamicWindowsFlag = new FlagOption(
            "resizeAllWindows", 'b', "Should the comparison windows for old learners also be dynamic?");
    public FloatOption thresholdOption = new FloatOption("threshold", 't', "Threshold for resizing", 0.65);

    int windowSize;
    int defaultSize;
    int windowIncrements;
    int minWindowSize;
    int windowResizePolicy;
    double decisionThreshold;
    double priorEstimation;
    boolean backgroundDynamicWindows;
    boolean useOptions = true;
    protected String evaluatorType;

    private double totalWeightObserved;

    String createdBy;

    public RCARFWindowClassificationPerformanceEvaluator() {
        super();
    }

    public RCARFWindowClassificationPerformanceEvaluator(
            int windowSize,
            int windowIncrements,
            int minWindowSize,
            double priorEstimation,
            double decisionThreshold,
            boolean resizingEnabled,
            int windowResizePolicy,
            int indexPos,
            String createdBy) {
        this.indexPos = indexPos;
        this.windowSize = windowSize;
        this.defaultSize = windowSize;
        this.priorEstimation = priorEstimation;
        this.windowIncrements = windowIncrements;
        this.minWindowSize = minWindowSize;
        this.decisionThreshold = decisionThreshold;
        this.backgroundDynamicWindows = resizingEnabled;
        this.windowResizePolicy = windowResizePolicy;
        this.useOptions = false;
        this.createdBy = createdBy;
    }

    public synchronized void addModel(int indexPos, double priorEstimation, int windowSize) {
        ((DynamicWindowEstimator) this.weightCorrect).addNewModel(indexPos, priorEstimation, windowSize);
    }

    public synchronized void deleteModel(int indexPos) {
        ((DynamicWindowEstimator) this.weightCorrect).deleteModel(indexPos);
    }

    public synchronized boolean containsIndex(int indexPos) {
        return this.weightCorrect != null && ((DynamicWindowEstimator) this.weightCorrect).contains(indexPos);
    }

    public synchronized int getAmountOfApplicableModels() {
        return this.weightCorrect == null
                ? 0
                : ((DynamicWindowEstimator) this.weightCorrect).getAmountOfApplicableModels();
    }

    public synchronized int getCurrentSize(int ensembleIndex) {
        return ((DynamicWindowEstimator) this.weightCorrect).getActualSize(ensembleIndex);
    }

    public synchronized int getWindowSize(int ensembleIndex) {
        return ((DynamicWindowEstimator) this.weightCorrect).getMaxCurrentSize(ensembleIndex);
    }

    @Override
    public synchronized void reset() {
        this.windowSize = this.defaultSize;
        reset(this.numClasses);
    }

    @Override
    public synchronized void reset(int numClasses) {
        this.numClasses = numClasses;
        this.weightCorrect = newEstimator();
        this.totalWeightObserved = 0;
    }

    @Override
    public synchronized void addResult(Example<Instance> example, double[] classVotes) {
        Instance inst = example.getData();
        double weight = inst.weight();
        if (!inst.classIsMissing()) {
            int trueClass = (int) inst.classValue();
            int predictedClass = Utils.maxIndex(classVotes);
            if (weight > 0.0) {
                if (this.weightCorrect == null) {
                    reset(inst.dataset().numClasses());
                } else if (this.totalWeightObserved == 0) {
                    this.numClasses = inst.dataset().numClasses();
                }
                this.totalWeightObserved += weight;
                this.weightCorrect.add(predictedClass == trueClass ? 1.0 : 0.0);
            }
        }
    }

    @Override
    public synchronized double getTotalWeightObserved() {
        return this.totalWeightObserved;
    }

    @Override
    public synchronized double getFractionCorrectlyClassified() {
        return super.getFractionCorrectlyClassified();
    }

    @Override
    public synchronized double getFractionIncorrectlyClassified() {
        return super.getFractionIncorrectlyClassified();
    }

    @Override
    public synchronized Measurement[] getPerformanceMeasurements() {
        return new Measurement[] {
            new Measurement("classified instances", getTotalWeightObserved()),
            new Measurement("classifications correct (percent)", getFractionCorrectlyClassified() * 100.0)
        };
    }

    public synchronized double getFractionIncorrectlyClassified(int ensembleIndex) {
        return 1.0 - getFractionCorrectlyClassified(ensembleIndex);
    }

    public synchronized double getFractionCorrectlyClassified(int ensembleIndex) {
        return ((DynamicWindowEstimator) this.weightCorrect).estimation(ensembleIndex);
    }

    @Override
    protected synchronized Estimator newEstimator() {
        int id = nextEstimatorId();
        if (this.useOptions) {
            return new DynamicWindowEstimator(
                    this.widthOption.getValue(),
                    this.widthIncrementsOption.getValue(),
                    this.minWidthOption.getValue(),
                    -1,
                    this.thresholdOption.getValue(),
                    this.backgroundDynamicWindowsFlag.isSet(),
                    2,
                    id,
                    0);
        }
        return new DynamicWindowEstimator(
                this.windowSize,
                this.windowIncrements,
                this.minWindowSize,
                this.priorEstimation,
                this.decisionThreshold,
                this.backgroundDynamicWindows,
                this.windowResizePolicy,
                id,
                this.indexPos);
    }

    public String getEvaluatorType() {
        return this.evaluatorType;
    }

    public void setEvaluatorType(String evaluatorType) {
        this.evaluatorType = evaluatorType;
    }

    public class DynamicWindowEstimator implements Estimator {

        private static final long serialVersionUID = -6525799997539109003L;
        public int estimatorID;

        ArrayList<Double> window;
        protected HashMap<Integer, Integer> SizeWindows;
        protected HashMap<Integer, Integer> defaultSizes;

        protected int minSize;
        protected int sizeIncrements;
        protected int windowResizePolicy;
        protected boolean resizingEnabled;

        protected HashMap<Integer, Double> priorEstimations;
        protected double threshold;

        protected double len;
        protected double sum;

        public DynamicWindowEstimator(
                int initialSize,
                int sizeIncrements,
                int minSize,
                double priorEstimation,
                double threshold,
                boolean resizingEnabled,
                int windowResizePolicy,
                int estimatorID,
                int index) {
            this.estimatorID = estimatorID;
            this.window = new ArrayList<Double>();

            this.SizeWindows = new HashMap<Integer, Integer>();
            this.SizeWindows.put(index, initialSize);

            this.defaultSizes = new HashMap<Integer, Integer>();
            this.defaultSizes.put(index, initialSize);

            this.priorEstimations = new HashMap<Integer, Double>();
            this.priorEstimations.put(index, priorEstimation);

            this.sizeIncrements = sizeIncrements;
            this.minSize = minSize;
            this.threshold = threshold;
            this.resizingEnabled = resizingEnabled;
            this.windowResizePolicy = windowResizePolicy;

            if (this.windowResizePolicy == -1) {
                this.len = 0.0;
                this.sum = 0.0;
            }
        }

        public int getAmountOfApplicableModels() {
            return this.SizeWindows.size();
        }

        public void addNewModel(int index, double priorEstimation, int windowSize) {
            this.SizeWindows.put(index, windowSize);
            this.defaultSizes.put(index, windowSize);
            this.priorEstimations.put(index, priorEstimation);
        }

        public void deleteModel(int index) {
            this.SizeWindows.remove(index);
            this.defaultSizes.remove(index);
            this.priorEstimations.remove(index);
        }

        public boolean contains(int index) {
            return this.SizeWindows.containsKey(index);
        }

        public int getMaxCurrentSize(int pos) {
            return this.SizeWindows.get(pos);
        }

        public int getActualSize(int pos) {
            return getSublist(this.SizeWindows.get(pos)).size();
        }

        public void add_basic(double value) {
            this.sum += value;
            this.len++;
        }

        public double estimation_basic() {
            return this.sum / this.len;
        }

        @Override
        public void add(double value) {
            if (this.windowResizePolicy == -1) {
                add_basic(value);
            } else {
                // Keep a small lookbehind margin (max window + 3 increments) so larger-subwindow checks have buffered history.
                this.window.add(value);
                if (!this.SizeWindows.isEmpty()) {
                    int maxKeep = Math.max(
                            Collections.max(this.SizeWindows.values()) + this.sizeIncrements * 3,
                            this.minSize + this.sizeIncrements * 3);
                    if (this.window.size() > maxKeep) {
                        this.window.remove(0);
                    }
                }
                // Re-evaluate each tracked model's window size (grow, shrink, or keep) after every observed instance.
                for (Entry<Integer, Integer> modelWindows : this.SizeWindows.entrySet()) {
                    if (this.resizingEnabled) {
                        updateWindowSize(modelWindows.getKey());
                    }
                }
            }
        }

        public double estimation(int pos) {
            if (this.windowResizePolicy == -1) {
                return estimation_basic();
            }
            Integer sz = this.SizeWindows.get(pos);
            if (sz == null) {
                return 0.0;
            }
            return estimateAccuracy(getSublist(sz));
        }

        @Override
        public double estimation() {
            if (this.windowResizePolicy == -1) {
                return estimation_basic();
            }
            Integer sz = this.SizeWindows.get(0);
            if (sz == null) {
                sz = this.SizeWindows.get(indexPos);
            }
            if (sz == null) {
                return 0.0;
            }
            return estimateAccuracy(getSublist(sz));
        }

        public double getSmallerWindowEstimation(int pos) {
            return estimateAccuracy(getSublist(Math.max(1, this.SizeWindows.get(pos) - this.sizeIncrements)));
        }

        public double getLargeWindowEstimation(int pos) {
            return estimateAccuracy(getSublist(this.SizeWindows.get(pos) + this.sizeIncrements));
        }

        public List<Double> getSublist(int desiredSize) {
            int safeDesired = Math.max(0, desiredSize);
            return this.window.subList(Math.max(this.window.size() - safeDesired, 0), this.window.size());
        }

        public double estimateAccuracy(List<Double> list) {
            double total = 0.0;
            if (!list.isEmpty()) {
                for (Double val : list) {
                    total += val;
                }
                return total / (double) list.size();
            }
            return total;
        }

        private void shrinkWindowForPos(int pos) {
            int updated = this.SizeWindows.get(pos) - this.sizeIncrements;
            this.SizeWindows.put(pos, updated);
            if (updated <= this.minSize) {
                this.SizeWindows.put(pos, this.minSize);
            } else if (getActualSize(pos) > this.minSize) {
                // Trim oldest buffered observations only when shrinking the largest window across tracked models.
                if (this.SizeWindows.get(pos).equals(Collections.max(this.SizeWindows.values()))) {
                    for (int n = 1; n <= this.sizeIncrements && !this.window.isEmpty(); n++) {
                        this.window.remove(0);
                    }
                }
            }
        }

        public void updateWindowSize(int pos) {
            switch (this.windowResizePolicy) {
                case -1:
                    this.SizeWindows.put(pos, this.SizeWindows.get(pos) + this.sizeIncrements);
                    break;
                case 0:
                    // Compare windowed error (1 - accuracy) against pre-warning prior error.
                    if ((1.0 - estimation(pos)) <= this.priorEstimations.get(pos)) {
                        this.SizeWindows.put(pos, this.SizeWindows.get(pos) + this.sizeIncrements);
                    } else {
                        shrinkWindowForPos(pos);
                    }
                    break;
                case 1:
                    // Grow window if windowed error does not exceed prior error by more than threshold.
                    if ((1.0 - estimation(pos)) - this.priorEstimations.get(pos) <= this.threshold) {
                        this.SizeWindows.put(pos, this.SizeWindows.get(pos) + this.sizeIncrements);
                    } else {
                        shrinkWindowForPos(pos);
                    }
                    break;
                case 2:
                case 3:
                    // Select window direction with highest accuracy among current, larger, and smaller subwindows.
                    double accCurrent = estimation(pos);
                    double accLarger = getLargeWindowEstimation(pos);
                    double accSmaller = getSmallerWindowEstimation(pos);
                    if (accLarger > accCurrent && accLarger > accSmaller) {
                        this.SizeWindows.put(pos, this.SizeWindows.get(pos) + this.sizeIncrements);
                    } else if (accSmaller > accCurrent && accSmaller > accLarger) {
                        shrinkWindowForPos(pos);
                    }
                    break;
                default:
                    break;
            }
        }
    }
}
