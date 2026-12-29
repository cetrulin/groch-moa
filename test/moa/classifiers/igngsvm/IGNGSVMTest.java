/*
 *    IGNGSVMTest.java
 *
 *    @author Andres L. Suarez-Cetrulo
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

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertTrue;

import com.yahoo.labs.samoa.instances.Instance;
import com.yahoo.labs.samoa.instances.InstancesHeader;
import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import moa.capabilities.Capability;
import moa.core.Utils;
import moa.streams.generators.SEAGenerator;
import org.junit.Test;

/**
 * Unit tests for {@link IGNGSVM}.
 */
public class IGNGSVMTest {

    private static Instance[] generateSeaStream(int n, int seed) {
        SEAGenerator gen = new SEAGenerator();
        gen.functionOption.setValue(1);
        gen.instanceRandomSeedOption.setValue(seed);
        gen.prepareForUse();
        Instance[] out = new Instance[n];
        for (int i = 0; i < n; i++) {
            out[i] = gen.nextInstance().getData().copy();
        }
        return out;
    }

    @Test
    public void testBlockTrainingSupportVectorInheritanceWilsonModesAndSilentDefault() {
        Instance[] stream = generateSeaStream(600, 7);
        InstancesHeader header = new InstancesHeader(stream[0].dataset());

        PrintStream origOut = System.out;
        ByteArrayOutputStream captured = new ByteArrayOutputStream();
        try {
            System.setOut(new PrintStream(captured));

            for (int inheritanceMode : new int[] {0, 1}) {
                for (int wilsonMode : new int[] {0, 1}) {
                    IGNGSVM learner = new IGNGSVM();
                    learner.blocksSizeOption.setValue(150);
                    learner.lambdaOption.setValue(10);
                    learner.stoppingModeOption.setValue(20.0);
                    learner.svInheritanceOption.setValue(inheritanceMode);
                    learner.wilsonModeOption.setValue(wilsonMode);
                    learner.smoteNeighborsOption.setValue(3);
                    learner.setModelContext(header);
                    learner.prepareForUse();
                    learner.resetLearning();

                    assertTrue(learner.defineImmutableCapabilities().hasCapability(Capability.VIEW_STANDARD));
                    assertTrue(learner.defineImmutableCapabilities().hasCapability(Capability.VIEW_LITE));

                    int evalCount = 0;
                    int correctAfterFirstBlock = 0;
                    for (int i = 0; i < stream.length; i++) {
                        double[] votes = learner.getVotesForInstance(stream[i]);
                        if (i >= 150) {
                            evalCount++;
                            if (Utils.maxIndex(votes) == (int) stream[i].classValue()) {
                                correctAfterFirstBlock++;
                            }
                        }
                        learner.trainOnInstance(stream[i]);
                    }

                    double postWarmupAcc = 100.0 * correctAfterFirstBlock / evalCount;
                    assertTrue(
                            "Expected post-block IGNGSVM accuracy > 70% (mode="
                                    + inheritanceMode
                                    + ", wilson="
                                    + wilsonMode
                                    + "), got "
                                    + postWarmupAcc,
                            postWarmupAcc > 70.0);
                    assertTrue("Expected SMO Support Vectors to be extracted", learner.SV.size() > 0);

                    IGNGSVM copy = (IGNGSVM) learner.copy();
                    assertNotNull(copy);
                    assertEquals(stream[0].numClasses(), copy.getVotesForInstance(stream[0]).length);
                }
            }
        } finally {
            System.setOut(origOut);
        }
        assertEquals("Expected zero stdout bytes at default consoleLogLevel=0", 0, captured.size());
    }

    @Test
    public void testDegenerateIdenticalVectorsNonFiniteRowsAndUpdateableBaseLearner() {
        Instance[] base = generateSeaStream(50, 13);
        InstancesHeader header = new InstancesHeader(base[0].dataset());

        IGNGSVM learner = new IGNGSVM();
        learner.blocksSizeOption.setValue(20);
        learner.lambdaOption.setValue(5);
        learner.stoppingModeOption.setValue(25.0);
        learner.setModelContext(header);
        learner.prepareForUse();
        learner.resetLearning();

        // Non-finite attributes must be ignored without corrupting the block buffer.
        Instance nanInst = base[0].copy();
        nanInst.setValue(0, Double.NaN);
        learner.trainOnInstance(nanInst);
        assertEquals(0, learner.numberInstances);

        // Feed 10 identical class-0 samples and 10 identical class-1 samples: must terminate cleanly.
        Instance c0 = null;
        Instance c1 = null;
        for (Instance inst : base) {
            if ((int) inst.classValue() == 0 && c0 == null) {
                c0 = inst.copy();
            } else if ((int) inst.classValue() == 1 && c1 == null) {
                c1 = inst.copy();
            }
        }
        assertNotNull(c0);
        assertNotNull(c1);
        for (int i = 0; i < 10; i++) {
            learner.trainOnInstance(c0.copy());
            learner.trainOnInstance(c1.copy());
        }
        assertTrue("Expected classifier to enable predictions after degenerate block", learner.isClassificationEnabled);

        // Updateable Weka classifier path (online per-instance update without block buffering).
        IGNGSVM onlineWeka = new IGNGSVM();
        onlineWeka.baseLearnerOption.setValueViaCLIString("weka.classifiers.bayes.NaiveBayesUpdateable");
        onlineWeka.setModelContext(header);
        onlineWeka.prepareForUse();
        onlineWeka.resetLearning();
        for (Instance inst : base) {
            onlineWeka.trainOnInstance(inst);
        }
        assertEquals(2, onlineWeka.getVotesForInstance(base[0]).length);

        // Attribute-0 boundary mode (-T 1) must train the completed block and keep the boundary instance for the next block.
        IGNGSVM boundaryLearner = new IGNGSVM();
        boundaryLearner.blocksModeOption.setValue(1);
        boundaryLearner.lambdaOption.setValue(5);
        boundaryLearner.stoppingModeOption.setValue(25.0);
        boundaryLearner.setModelContext(header);
        boundaryLearner.prepareForUse();
        boundaryLearner.resetLearning();
        for (int i = 0; i < 12; i++) {
            Instance seg0 = base[i].copy();
            seg0.setValue(0, 0.0);
            boundaryLearner.trainOnInstance(seg0);
        }
        Instance boundaryCross = base[12].copy();
        boundaryCross.setValue(0, 1.0);
        boundaryLearner.trainOnInstance(boundaryCross);
        assertTrue("Expected boundary change to trigger block training", boundaryLearner.isClassificationEnabled);
        assertEquals("Boundary-crossing instance must open the next block buffer", 1, boundaryLearner.samoaBlockBuffer.size());
        assertEquals(1.0, boundaryLearner.samoaBlockBuffer.get(0).value(0), 1e-12);
    }
}
