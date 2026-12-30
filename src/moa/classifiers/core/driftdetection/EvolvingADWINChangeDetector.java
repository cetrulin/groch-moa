/*
 *    EvolvingADWINChangeDetector.java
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
package moa.classifiers.core.driftdetection;

import com.github.javacliparser.FloatOption;
import moa.core.ObjectRepository;
import moa.tasks.TaskMonitor;

/**
 * Change detector backed by MOA's {@link ADWIN} estimator with runtime-mutable
 * confidence parameter {@code delta}, used by {@link moa.classifiers.meta.EvolvingRCARF}
 * to assign heterogeneous drift and warning sensitivities across ensemble members.
 *
 * @author Andres L. Suarez-Cetrulo (andres dot suarez-cetrulo at ucd dot ie)
 */
public class EvolvingADWINChangeDetector extends AbstractChangeDetector {

    private static final long serialVersionUID = 1L;

    protected ADWIN adwin;

    protected double currentDelta;

    public FloatOption deltaAdwinOption = new FloatOption(
            "deltaAdwin", 'a', "Confidence parameter delta for ADWIN change detection.", 0.002, 0.0, 1.0);

    public EvolvingADWINChangeDetector() {
        this.currentDelta = this.deltaAdwinOption.getValue();
    }

    public EvolvingADWINChangeDetector(double deltaAdwin) {
        this.deltaAdwinOption.setValue(deltaAdwin);
        this.currentDelta = deltaAdwin;
    }

    @Override
    public void input(double inputValue) {
        if (this.adwin == null) {
            resetLearning();
        }
        this.isChangeDetected = false;
        double previousEstimation = this.adwin.getEstimation();
        if (this.adwin.setInput(inputValue, this.currentDelta)) {
            if (this.adwin.getEstimation() > previousEstimation) {
                this.isChangeDetected = true;
            }
        }
        this.isWarningZone = false;
        this.delay = 0.0;
        this.estimation = this.adwin.getEstimation();
    }

    @Override
    public void resetLearning() {
        super.resetLearning();
        this.currentDelta = this.deltaAdwinOption.getValue();
        this.adwin = new ADWIN(this.currentDelta);
    }

    /**
     * Updates the active ADWIN confidence level {@code delta}.
     *
     * @param delta confidence threshold in {@code [0, 1]}
     */
    public void setDelta(double delta) {
        this.deltaAdwinOption.setValue(delta);
        this.currentDelta = delta;
        if (this.adwin == null) {
            this.adwin = new ADWIN(this.currentDelta);
        }
    }

    /**
     * Returns the active ADWIN confidence level {@code delta}.
     *
     * @return current delta value
     */
    public double getDelta() {
        if (this.adwin == null) {
            this.currentDelta = this.deltaAdwinOption.getValue();
            this.adwin = new ADWIN(this.currentDelta);
        }
        return this.currentDelta;
    }

    @Override
    public void getDescription(StringBuilder sb, int indent) {
        sb.append("EvolvingADWINChangeDetector(delta=").append(this.currentDelta).append(')');
    }

    @Override
    protected void prepareForUseImpl(TaskMonitor monitor, ObjectRepository repository) {
        this.currentDelta = this.deltaAdwinOption.getValue();
    }
}
